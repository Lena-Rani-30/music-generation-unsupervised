# vae.py
# Task 2: variational autoencoder for multi-genre music generation
#
# extends the basic autoencoder by making the latent space probabilistic.
# instead of encoding to a single point z, we encode to a distribution:
#   q_phi(z|X) = N(mu(X), sigma(X))
#
# the reparameterization trick lets us backprop through the sampling:
#   z = mu + sigma * epsilon,   epsilon ~ N(0, I)
#
# VAE loss = reconstruction loss + beta * KL divergence
#   L_VAE = L_recon + beta * D_KL(q_phi(z|X) || p(z))
#
# KL term has a closed form for gaussians:
#   D_KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import VAE_HIDDEN, VAE_LATENT, VAE_LAYERS, VAE_BETA, VOCAB_SIZE, SEQ_LEN


class VAEEncoder(nn.Module):
    """
    encodes input sequence to (mu, log_var) parameters of the latent distribution
    q_phi(z|X) = N(mu(X), sigma(X))
    """

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=VAE_HIDDEN, latent=VAE_LATENT, n_layers=VAE_LAYERS):
        super().__init__()

        self.emb     = nn.Embedding(vocab_size, emb_dim)
        self.lstm    = nn.LSTM(emb_dim, hidden, num_layers=n_layers, batch_first=True)

        # two separate heads for mu and log variance
        self.mu_head  = nn.Linear(hidden, latent)
        self.var_head = nn.Linear(hidden, latent)

    def forward(self, x):
        emb = self.emb(x)
        _, (h, _) = self.lstm(emb)
        h_last = h[-1]   # (B, hidden)

        mu      = self.mu_head(h_last)
        log_var = self.var_head(h_last)
        return mu, log_var


class VAEDecoder(nn.Module):
    """
    decodes latent z back to a token sequence
    """

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=VAE_HIDDEN, latent=VAE_LATENT, n_layers=VAE_LAYERS, seq_len=SEQ_LEN):
        super().__init__()

        self.seq_len  = seq_len
        self.hidden   = hidden
        self.n_layers = n_layers

        self.z_proj = nn.Linear(latent, n_layers * hidden)
        self.emb    = nn.Embedding(vocab_size, emb_dim)
        self.lstm   = nn.LSTM(emb_dim, hidden, num_layers=n_layers, batch_first=True)
        self.out    = nn.Linear(hidden, vocab_size)

    def forward(self, z, target=None):
        B = z.size(0)

        h = self.z_proj(z).view(B, self.n_layers, self.hidden).permute(1, 0, 2).contiguous()
        c = torch.zeros_like(h)

        if target is not None:
            start = torch.zeros(B, 1, dtype=torch.long, device=z.device)
            inp   = torch.cat([start, target[:, :-1]], dim=1)
            emb   = self.emb(inp)
            out, _ = self.lstm(emb, (h, c))
            return self.out(out)
        else:
            # autoregressive at inference time
            tok  = torch.zeros(B, 1, dtype=torch.long, device=z.device)
            outs = []
            for _ in range(self.seq_len):
                emb = self.emb(tok)
                step_out, (h, c) = self.lstm(emb, (h, c))
                logit = self.out(step_out)
                outs.append(logit)
                tok = logit.argmax(dim=-1)
            return torch.cat(outs, dim=1)


class MusicVAE(nn.Module):

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=VAE_HIDDEN, latent=VAE_LATENT, n_layers=VAE_LAYERS,
                 seq_len=SEQ_LEN, beta=VAE_BETA):
        super().__init__()

        self.beta    = beta
        self.latent  = latent
        self.encoder = VAEEncoder(vocab_size, emb_dim, hidden, latent, n_layers)
        self.decoder = VAEDecoder(vocab_size, emb_dim, hidden, latent, n_layers, seq_len)

    def reparameterize(self, mu, log_var):
        """
        z = mu + sigma * epsilon,   epsilon ~ N(0, I)
        sigma = exp(0.5 * log_var)
        """
        sigma = torch.exp(0.5 * log_var)
        eps   = torch.randn_like(sigma)
        return mu + sigma * eps

    def kl_loss(self, mu, log_var):
        """
        D_KL(q_phi(z|X) || p(z)) = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        returns mean over batch
        """
        return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z           = self.reparameterize(mu, log_var)
        logits      = self.decoder(z, target=x)
        return logits, mu, log_var

    def compute_loss(self, logits, x, mu, log_var):
        """
        L_VAE = L_recon + beta * D_KL
        """
        B, T, V = logits.shape
        l_recon = F.cross_entropy(logits.view(B * T, V), x.view(B * T))
        l_kl    = self.kl_loss(mu, log_var)
        total   = l_recon + self.beta * l_kl
        return total, l_recon, l_kl

    def sample(self, n, device):
        """sample n sequences from the prior p(z) = N(0, I)"""
        z = torch.randn(n, self.latent, device=device)
        return self.decoder(z)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
