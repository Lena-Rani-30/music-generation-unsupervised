# train_transformer.py
# Task 3: training the transformer for long-form music generation
#
# Algorithm 3:
#   Require: tokenized dataset D = {x_1,...,x_T}
#   Require: transformer params theta, epochs E
#   1: init transformer p_theta
#   2: for epoch = 1 to E:
#   3:   for each sequence X in D:
#   4:     for t = 1 to T:
#   5:       predict distribution p_theta(x_t | x_{<t})
#   6:     end
#   7:     L_TR = -sum_t log p_theta(x_t | x_{<t})
#   8:     theta <- theta - eta * grad(L_TR)
#   9:   end
#  10: end
#  11: generate: x_t ~ p_theta(x_t | x_{<t})  iteratively
#  12: output MIDI files

import os
import sys
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.transformer import MusicTransformer
from src.config import (
    TR_EPOCHS, TR_LR, TR_BATCH, TR_DMODEL, TR_HEADS, TR_LAYERS,
    TR_FFN_DIM, TR_DROP, TR_MAX_LEN, VOCAB_SIZE, SEQ_LEN, GENRES, SEED,
    SPLIT_DIR, MIDI_OUT_DIR, PLOTS_DIR
)
from src.generation.midi_export import save_tokens_as_midi

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_loader():
    xp = os.path.join(SPLIT_DIR, "train_tokens.npy")
    yp = os.path.join(SPLIT_DIR, "train_labels.npy")

    if os.path.exists(xp):
        X = np.load(xp)
    else:
        print("  no dataset, generating synthetic data")
        X = np.random.randint(0, VOCAB_SIZE, (1000, SEQ_LEN), dtype=np.int64)

    y = np.load(yp) if os.path.exists(yp) else np.zeros(len(X), dtype=np.int64)

    ds = TensorDataset(
        torch.tensor(X, dtype=torch.long),
        torch.tensor(y, dtype=torch.long)
    )
    return DataLoader(ds, batch_size=TR_BATCH, shuffle=True, drop_last=True)


def train(epochs=TR_EPOCHS, lr=TR_LR, device=DEVICE, save=True):

    # step 1: init transformer
    model = MusicTransformer(
        vocab_size=VOCAB_SIZE, n_genres=len(GENRES),
        d_model=TR_DMODEL, n_heads=TR_HEADS, n_layers=TR_LAYERS,
        ffn_dim=TR_FFN_DIM, dropout=TR_DROP, max_len=TR_MAX_LEN
    ).to(device)

    # using AdamW with cosine LR schedule - seemed to train better than plain Adam
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loader    = get_loader()

    loss_log = []
    ppl_log  = []

    # step 2: epoch loop
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0

        # step 3: sequence loop
        for (X, genre) in tqdm(loader, desc=f"transformer ep {ep}/{epochs}", leave=False):
            X     = X.to(device)
            genre = genre.to(device)

            # shift input/target: predict each token from all previous ones
            # steps 4-5: p_theta(x_t | x_{<t})
            inp    = X[:, :-1]
            target = X[:, 1:]

            logits = model(inp, genre)   # (B, T-1, vocab)

            # step 7: L_TR = -sum log p_theta(x_t | x_{<t})
            L_TR = model.calc_loss(logits, target)

            # step 8: update
            optimizer.zero_grad()
            L_TR.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running += L_TR.item()

        scheduler.step()

        avg_loss = running / len(loader)
        ppl      = MusicTransformer.perplexity(torch.tensor(avg_loss)).item()
        loss_log.append(avg_loss)
        ppl_log.append(ppl)

        print(f"  ep {ep:3d}  |  L_TR={avg_loss:.4f}  perplexity={ppl:.2f}")

    # step 11: generate by iterative sampling x_t ~ p_theta(x_t | x_{<t})
    model.eval()
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    seed = torch.zeros(1, 4, dtype=torch.long, device=device)

    for i in range(10):
        g_id   = torch.tensor([i % len(GENRES)], device=device)
        tokens = model.generate(seed, max_new=512, genre=g_id, temp=0.9)
        seq    = tokens[0].cpu().numpy()
        # step 12: output MIDI
        out = os.path.join(MIDI_OUT_DIR, f"task3_transformer_{i+1}.mid")
        save_tokens_as_midi(seq.tolist(), out)
        print(f"  saved: {out}")

    # loss + perplexity plot
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ep_range = range(1, epochs + 1)

    ax1.plot(ep_range, loss_log, lw=1.8, color="#0f766e")
    ax1.set_title("L_TR"); ax1.set_xlabel("Epoch"); ax1.grid(alpha=0.3)

    ax2.plot(ep_range, ppl_log, lw=1.8, color="#c2410c")
    ax2.set_title("Perplexity = exp(L_TR)"); ax2.set_xlabel("Epoch"); ax2.grid(alpha=0.3)

    plt.suptitle("Task 3 – Transformer Training", fontsize=12)
    plt.tight_layout()
    pp = os.path.join(PLOTS_DIR, "task3_transformer_loss.png")
    plt.savefig(pp, dpi=150); plt.close()
    print(f"  plots -> {pp}")

    if save:
        torch.save(model.state_dict(), "task3_transformer.pt")
        print("  model saved: task3_transformer.pt")

    return model, loss_log, ppl_log


if __name__ == "__main__":
    train()
