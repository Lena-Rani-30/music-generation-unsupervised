# sample_latent.py
# helper functions for sampling from the latent space
# used by Task 1 (AE) and Task 2 (VAE) to generate new music

import torch
from src.config import AE_LATENT


def draw_latent_samples(n, latent_dim=AE_LATENT, device=None):
    """
    samples n latent vectors from N(0, I)
    this is the standard prior for both the AE and VAE
    """
    if device is None:
        device = torch.device("cpu")
    return torch.randn(n, latent_dim, device=device)


def interpolate(z1, z2, n_steps=8):
    """
    linearly interpolates between two latent codes z1 and z2.
    useful for exploring the latent space and checking if the VAE
    has learned smooth representations.

    returns a (n_steps, latent_dim) tensor
    """
    alphas = torch.linspace(0.0, 1.0, n_steps, device=z1.device)
    interp = [(1 - a) * z1 + a * z2 for a in alphas]
    return torch.stack(interp, dim=0)
