# train_ae.py
# Task 1: training loop for the LSTM autoencoder
#
# Algorithm 1 from the project spec:
#   Require: dataset D = {X_i}^N, encoder f_phi, decoder g_theta
#   Require: epochs E, learning rate eta
#   1: init params phi, theta
#   2: for epoch = 1 to E:
#   3:   for each batch X in D:
#   4:     z = f_phi(X)                   <- encode
#   5:     X_hat = g_theta(z)             <- decode
#   6:     L_AE = ||X - X_hat||^2        <- compute loss
#   7:     (phi, theta) <- (phi, theta) - eta * grad(L_AE)   <- update
#   8:   end
#   9: end
#  10: generate by sampling z
#  11: output MIDI files

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.autoencoder import LSTMAutoencoder
from src.config import (
    AE_EPOCHS, AE_LR, AE_BATCH, AE_LATENT, AE_HIDDEN, AE_LAYERS,
    VOCAB_SIZE, SEQ_LEN, SEED, SPLIT_DIR, MIDI_OUT_DIR, PLOTS_DIR
)
from src.generation.sample_latent import draw_latent_samples
from src.generation.midi_export import save_tokens_as_midi

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {DEVICE}")


def get_dataloader():
    fpath = os.path.join(SPLIT_DIR, "train_tokens.npy")
    if os.path.exists(fpath):
        data = np.load(fpath)
        print(f"  loaded {len(data)} training windows")
    else:
        print("  no dataset found, using random synthetic data for testing")
        data = np.random.randint(0, VOCAB_SIZE, size=(500, SEQ_LEN), dtype=np.int64)

    X      = torch.tensor(data, dtype=torch.long)
    ds     = TensorDataset(X)
    loader = DataLoader(ds, batch_size=AE_BATCH, shuffle=True, drop_last=True)
    return loader


def train(epochs=AE_EPOCHS, lr=AE_LR, device=DEVICE, save=True):

    # step 1: init params
    model     = LSTMAutoencoder(
        vocab_size=VOCAB_SIZE, hidden=AE_HIDDEN,
        latent=AE_LATENT, n_layers=AE_LAYERS, seq_len=SEQ_LEN
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn   = nn.CrossEntropyLoss()
    loader    = get_dataloader()
    losses    = []

    # step 2: epoch loop
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0

        # step 3: batch loop
        for (X,) in tqdm(loader, desc=f"epoch {ep}/{epochs}", leave=False):
            X = X.to(device)

            # step 4 & 5: encode then decode
            logits, z = model(X)   # logits: (B, T, vocab), z: (B, latent)

            # step 6: L_AE = ||X - X_hat||^2
            B, T, V = logits.shape
            L_AE = loss_fn(logits.view(B * T, V), X.view(B * T))

            # step 7: gradient update
            optimizer.zero_grad()
            L_AE.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += L_AE.item()

        avg = running / len(loader)
        losses.append(avg)
        print(f"  epoch {ep:3d}  |  L_AE = {avg:.4f}")

    # step 10: generate by sampling random z vectors
    model.eval()
    with torch.no_grad():
        z_samples = draw_latent_samples(5, AE_LATENT, device)
        out_logits = model.decode(z_samples)        # (5, T, vocab)
        gen_tokens = out_logits.argmax(dim=-1).cpu().numpy()

    # step 11: save as MIDI
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    for i, seq in enumerate(gen_tokens):
        out_path = os.path.join(MIDI_OUT_DIR, f"task1_sample_{i+1}.mid")
        save_tokens_as_midi(seq.tolist(), out_path)

    # save loss curve
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs + 1), losses, marker="o", ms=3, lw=1.5, color="#1d4ed8")
    plt.xlabel("Epoch")
    plt.ylabel("L_AE")
    plt.title("Task 1 – Reconstruction Loss (LSTM Autoencoder)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    curve_path = os.path.join(PLOTS_DIR, "task1_loss_curve.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print(f"  loss curve -> {curve_path}")

    if save:
        torch.save(model.state_dict(), "task1_autoencoder.pt")
        print("  model saved: task1_autoencoder.pt")

    return model, losses


if __name__ == "__main__":
    train()
