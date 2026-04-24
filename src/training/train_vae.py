# train_vae.py
# Task 2: training the VAE for multi-genre music generation
#
# Algorithm 2 from spec:
#   Require: multi-genre dataset D = {X_i, y_i}
#   Require: encoder q_phi(z|X), decoder p_theta(X|z), KL weight beta
#   1: init params
#   2: for epoch = 1 to E:
#   3:   for batch X in D:
#   4:     (mu, sigma) = Encoder_phi(X)
#   5:     z = mu + sigma * epsilon,   epsilon ~ N(0, I)
#   6:     X_hat = Decoder_theta(z)
#   7:     L_recon = ||X - X_hat||^2
#   8:     L_KL = D_KL(q_phi(z|X) || p(z))
#   9:     L_VAE = L_recon + beta * L_KL
#  10:     update params
#  11:   end
#  12: end
#  13: sample z ~ N(0,I) to generate new music
#  14: output MIDI files

import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.vae import MusicVAE
from src.config import (
    VAE_EPOCHS, VAE_LR, VAE_BATCH, VAE_LATENT, VAE_HIDDEN, VAE_LAYERS, VAE_BETA,
    VOCAB_SIZE, SEQ_LEN, SEED, SPLIT_DIR, MIDI_OUT_DIR, PLOTS_DIR
)
from src.generation.midi_export import save_tokens_as_midi

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_loader():
    xp = os.path.join(SPLIT_DIR, "train_tokens.npy")
    yp = os.path.join(SPLIT_DIR, "train_labels.npy")

    if os.path.exists(xp) and os.path.exists(yp):
        X = np.load(xp)
        y = np.load(yp)
        print(f"  loaded {len(X)} windows across {len(set(y.tolist()))} genres")
    else:
        print("  no dataset found, creating synthetic placeholder data")
        X = np.random.randint(0, VOCAB_SIZE, (800, SEQ_LEN), dtype=np.int64)
        y = np.random.randint(0, 5, (800,), dtype=np.int64)

    ds = TensorDataset(torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=VAE_BATCH, shuffle=True, drop_last=True)


def train(epochs=VAE_EPOCHS, lr=VAE_LR, beta=VAE_BETA, device=DEVICE, save=True):

    # step 1: init
    model = MusicVAE(
        vocab_size=VOCAB_SIZE, hidden=VAE_HIDDEN,
        latent=VAE_LATENT, n_layers=VAE_LAYERS,
        seq_len=SEQ_LEN, beta=beta
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loader    = get_loader()

    hist = {"total": [], "recon": [], "kl": []}

    # step 2: epoch loop
    for ep in range(1, epochs + 1):
        model.train()
        tot_total = tot_recon = tot_kl = 0.0

        # step 3: batch loop
        for (X, _) in tqdm(loader, desc=f"VAE epoch {ep}/{epochs}", leave=False):
            X = X.to(device)

            # steps 4-6: encode -> sample z -> decode
            logits, mu, log_var = model(X)

            # steps 7-9: compute VAE loss
            L_VAE, L_recon, L_KL = model.compute_loss(logits, X, mu, log_var)

            # step 10: update
            optimizer.zero_grad()
            L_VAE.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_total += L_VAE.item()
            tot_recon += L_recon.item()
            tot_kl    += L_KL.item()

        n = len(loader)
        hist["total"].append(tot_total / n)
        hist["recon"].append(tot_recon / n)
        hist["kl"].append(tot_kl    / n)

        print(
            f"  epoch {ep:3d}  |  "
            f"L_VAE={hist['total'][-1]:.4f}  "
            f"L_recon={hist['recon'][-1]:.4f}  "
            f"L_KL={hist['kl'][-1]:.4f}"
        )

    # step 13: sample from prior N(0,I) to generate music
    model.eval()
    with torch.no_grad():
        sampled_logits = model.sample(8, device)
        gen_tokens     = sampled_logits.argmax(dim=-1).cpu().numpy()

    # step 14: save MIDI
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    for i, seq in enumerate(gen_tokens):
        p = os.path.join(MIDI_OUT_DIR, f"task2_vae_{i+1}.mid")
        save_tokens_as_midi(seq.tolist(), p)

    # plots
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ep_range  = range(1, epochs + 1)
    for ax, key, c, lbl in zip(
        axes,
        ["total", "recon", "kl"],
        ["#6d28d9", "#2563eb", "#dc2626"],
        ["L_VAE", "L_recon", "L_KL"]
    ):
        ax.plot(ep_range, hist[key], lw=1.8, color=c)
        ax.set_title(lbl); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)

    plt.suptitle("Task 2 – VAE Loss Components", fontsize=12)
    plt.tight_layout()
    ppath = os.path.join(PLOTS_DIR, "task2_vae_losses.png")
    plt.savefig(ppath, dpi=150); plt.close()
    print(f"  loss plots -> {ppath}")

    if save:
        torch.save(model.state_dict(), "task2_vae.pt")
        print("  model saved: task2_vae.pt")

    return model, hist


if __name__ == "__main__":
    train()
