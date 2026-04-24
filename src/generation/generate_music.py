# generate_music.py
# convenience script to load trained models and generate MIDI files
# run this after training is complete

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.autoencoder import LSTMAutoencoder
from src.models.vae         import MusicVAE
from src.models.transformer import MusicTransformer
from src.generation.sample_latent import draw_latent_samples, interpolate
from src.generation.midi_export   import save_tokens_as_midi, save_batch
from src.config import (
    VOCAB_SIZE, GENRES, SEQ_LEN, AE_LATENT, VAE_LATENT, MIDI_OUT_DIR
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_task1(weights="task1_autoencoder.pt", n=5):
    """generate samples from the LSTM autoencoder"""
    model = LSTMAutoencoder(vocab_size=VOCAB_SIZE, latent=AE_LATENT).to(DEVICE)

    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=DEVICE))
        print(f"  loaded weights from {weights}")
    else:
        print(f"  warning: {weights} not found, using random weights")

    model.eval()
    z = draw_latent_samples(n, AE_LATENT, DEVICE)

    with torch.no_grad():
        logits = model.decode(z)
    tokens = logits.argmax(dim=-1).cpu().numpy()

    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    for i, seq in enumerate(tokens):
        p = os.path.join(MIDI_OUT_DIR, f"task1_gen_{i+1}.mid")
        save_tokens_as_midi(seq.tolist(), p)
        print(f"  saved: {p}")


def run_task2(weights="task2_vae.pt", n=8, do_interpolation=True):
    """generate diverse multi-genre samples from the VAE"""
    model = MusicVAE(vocab_size=VOCAB_SIZE, latent=VAE_LATENT).to(DEVICE)

    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=DEVICE))

    model.eval()

    # sample from prior p(z) = N(0, I)
    with torch.no_grad():
        logits = model.sample(n, DEVICE)
    tokens = logits.argmax(dim=-1).cpu().numpy()

    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    for i, seq in enumerate(tokens):
        p = os.path.join(MIDI_OUT_DIR, f"task2_vae_{i+1}.mid")
        save_tokens_as_midi(seq.tolist(), p)
        print(f"  saved: {p}")

    # latent space interpolation (nice demo of what the VAE learned)
    if do_interpolation:
        z1 = draw_latent_samples(1, VAE_LATENT, DEVICE)[0]
        z2 = draw_latent_samples(1, VAE_LATENT, DEVICE)[0]
        z_path = interpolate(z1, z2, n_steps=8)   # 8 steps between two points in latent space

        with torch.no_grad():
            interp_logits = model.decode(z_path)
        interp_tokens = interp_logits.argmax(dim=-1).cpu().numpy()

        for i, seq in enumerate(interp_tokens):
            p = os.path.join(MIDI_OUT_DIR, f"task2_interp_{i+1}.mid")
            save_tokens_as_midi(seq.tolist(), p)
        print(f"  saved 8 interpolation MIDI files")


def run_task3(weights="task3_transformer.pt", n=10, length=512):
    """generate long-form music from the transformer"""
    model = MusicTransformer(vocab_size=VOCAB_SIZE, n_genres=len(GENRES)).to(DEVICE)

    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=DEVICE))

    model.eval()
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    seed = torch.zeros(1, 4, dtype=torch.long, device=DEVICE)

    for i in range(n):
        genre = torch.tensor([i % len(GENRES)], device=DEVICE)
        with torch.no_grad():
            tokens = model.generate(seed, max_new=length, genre=genre, temp=0.9)
        p = os.path.join(MIDI_OUT_DIR, f"task3_transformer_{i+1}.mid")
        save_tokens_as_midi(tokens[0].cpu().numpy().tolist(), p)
        print(f"  saved: {p}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=1, help="which task to generate for (1/2/3)")
    args = parser.parse_args()

    if args.task == 1:
        run_task1()
    elif args.task == 2:
        run_task2()
    elif args.task == 3:
        run_task3()
    else:
        print("usage: python generate_music.py --task [1|2|3]")
