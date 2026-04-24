# autoencoder.py
# Task 1: LSTM autoencoder for single-genre music generation
#
# the idea is simple: encoder compresses a sequence into a latent vector z,
# decoder tries to reconstruct the original sequence from z.
#
# z = f_phi(X)
# X_hat = g_theta(z)
# loss = sum over t of ||x_t - x_hat_t||^2
#
# in practice i use cross entropy since we're dealing with token indices
# which is basically the same thing for discrete sequences

import torch
import torch.nn as nn
from src.config import AE_HIDDEN, AE_LATENT, AE_LAYERS, VOCAB_SIZE, SEQ_LEN


class Encoder(nn.Module):
    """
    maps an input token sequence X to a latent vector z
    z = f_phi(X)
    """

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=AE_HIDDEN, latent=AE_LATENT, n_layers=AE_LAYERS):
        super().__init__()

        self.emb  = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=n_layers, batch_first=True)
        self.fc   = nn.Linear(hidden, latent)

    def forward(self, x):
        # x shape: (batch, seq_len) - integer token ids
        embedded = self.emb(x)                   # (B, T, emb_dim)
        _, (h, _) = self.lstm(embedded)          # h: (n_layers, B, hidden)
        h_top = h[-1]                             # take last layer: (B, hidden)
        z = self.fc(h_top)                        # (B, latent)
        return z


class Decoder(nn.Module):
    """
    takes z and reconstructs the token sequence
    X_hat = g_theta(z)
    """

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=AE_HIDDEN, latent=AE_LATENT, n_layers=AE_LAYERS, seq_len=SEQ_LEN):
        super().__init__()

        self.seq_len = seq_len
        self.hidden  = hidden
        self.n_layers = n_layers

        self.z_proj = nn.Linear(latent, n_layers * hidden)
        self.emb    = nn.Embedding(vocab_size, emb_dim)
        self.lstm   = nn.LSTM(emb_dim, hidden, num_layers=n_layers, batch_first=True)
        self.out    = nn.Linear(hidden, vocab_size)

    def forward(self, z, target=None):
        B = z.size(0)

        # init hidden state from z
        h = self.z_proj(z)                              # (B, n_layers * hidden)
        h = h.view(B, self.n_layers, self.hidden)
        h = h.permute(1, 0, 2).contiguous()             # (n_layers, B, hidden)
        c = torch.zeros_like(h)

        if target is not None:
            # teacher forcing during training
            # prepend a zeros token as the start token
            start = torch.zeros(B, 1, dtype=torch.long, device=z.device)
            inp   = torch.cat([start, target[:, :-1]], dim=1)   # (B, T)
            emb   = self.emb(inp)
            out, _ = self.lstm(emb, (h, c))
        else:
            # autoregressive generation at test time
            tok  = torch.zeros(B, 1, dtype=torch.long, device=z.device)
            outs = []
            for _ in range(self.seq_len):
                emb = self.emb(tok)
                out_step, (h, c) = self.lstm(emb, (h, c))
                logit = self.out(out_step)
                outs.append(logit)
                tok = logit.argmax(dim=-1)
            return torch.cat(outs, dim=1)   # (B, T, vocab)

        return self.out(out)   # (B, T, vocab)


class LSTMAutoencoder(nn.Module):
    """
    full autoencoder: encoder + decoder
    """

    def __init__(self, vocab_size=VOCAB_SIZE, emb_dim=128,
                 hidden=AE_HIDDEN, latent=AE_LATENT, n_layers=AE_LAYERS, seq_len=SEQ_LEN):
        super().__init__()
        self.encoder = Encoder(vocab_size, emb_dim, hidden, latent, n_layers)
        self.decoder = Decoder(vocab_size, emb_dim, hidden, latent, n_layers, seq_len)

    def forward(self, x):
        z      = self.encoder(x)
        logits = self.decoder(z, target=x)
        return logits, z

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
