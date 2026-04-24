# transformer.py
# Task 3: decoder-only transformer for long-form music generation
#
# uses autoregressive factorization:
#   p(X) = product_{t=1}^{T} p(x_t | x_{<t})
#
# training loss is standard cross entropy (negative log likelihood):
#   L_TR = -sum_{t=1}^{T} log p_theta(x_t | x_{<t})
#
# also adding a genre embedding so the model knows what style to generate:
#   h_t = Emb(x_t) + Emb(genre)
#
# perplexity metric:
#   PPL = exp( (1/T) * L_TR )
#
# note: im using pytorch's built-in TransformerDecoder with a dummy memory
# tensor. its a bit hacky but avoids implementing attention from scratch.
# could switch to a proper GPT-style block later if needed.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import (
    TR_DMODEL, TR_HEADS, TR_LAYERS, TR_FFN_DIM,
    TR_DROP, TR_MAX_LEN, VOCAB_SIZE, GENRES
)


class SinPositionalEncoding(nn.Module):
    """
    standard sinusoidal positional encoding from 'Attention is all you need'
    adds position info since transformers don't have recurrence
    """

    def __init__(self, d_model, max_len=TR_MAX_LEN, dropout=TR_DROP):
        super().__init__()
        self.drop = nn.Dropout(p=dropout)

        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.drop(x)


class MusicTransformer(nn.Module):
    """
    autoregressive transformer for music generation.
    predicts next token distribution given all previous tokens.
    """

    def __init__(self, vocab_size=VOCAB_SIZE, n_genres=len(GENRES),
                 d_model=TR_DMODEL, n_heads=TR_HEADS, n_layers=TR_LAYERS,
                 ffn_dim=TR_FFN_DIM, dropout=TR_DROP, max_len=TR_MAX_LEN):
        super().__init__()

        self.d_model = d_model

        # token embedding + genre conditioning
        # h_t = Emb(x_t) + Emb(genre)
        self.tok_emb   = nn.Embedding(vocab_size, d_model)
        self.genre_emb = nn.Embedding(n_genres, d_model)
        self.pos_enc   = SinPositionalEncoding(d_model, max_len, dropout)

        # transformer decoder (using itself as encoder with causal mask)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=ffn_dim, dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

        # causal mask so each position can only attend to itself and earlier positions
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x, genre=None):
        """
        x:     (B, T) token ids
        genre: (B,)   genre ids (optional)
        returns logits (B, T, vocab_size)
        """
        B, T = x.shape

        # scale embeddings then add positional encoding
        h = self.tok_emb(x) * math.sqrt(self.d_model)

        # add genre embedding if provided
        if genre is not None:
            h = h + self.genre_emb(genre).unsqueeze(1)

        h = self.pos_enc(h)

        # causal attention mask for this sequence length
        cmask = self.causal_mask[:T, :T]

        # dummy memory (no encoder in decoder-only setup)
        mem = torch.zeros(B, 1, self.d_model, device=x.device)
        out = self.transformer(h, mem, tgt_mask=cmask)

        return self.head(out)   # (B, T, vocab_size)

    def calc_loss(self, logits, target):
        """
        L_TR = -sum_t log p_theta(x_t | x_{<t})
        implemented as standard cross entropy
        """
        B, T, V = logits.shape
        return F.cross_entropy(logits.reshape(B * T, V), target.reshape(B * T))

    @staticmethod
    def perplexity(loss_val):
        """
        PPL = exp(1/T * L_TR)
        since loss_val is already the mean per-token NLL, PPL = exp(loss)
        """
        return torch.exp(loss_val)

    @torch.no_grad()
    def generate(self, seed, max_new=256, genre=None, temp=1.0, top_k=50):
        """
        autoregressively generates tokens one at a time:
          x_t ~ p_theta(x_t | x_{<t})

        seed:    (B, S) starting tokens
        max_new: how many new tokens to generate
        temp:    temperature for sampling (lower = more conservative)
        top_k:   only sample from top k tokens
        """
        self.eval()
        tokens = seed.clone()

        for _ in range(max_new):
            # truncate context to max length
            ctx    = tokens[:, -self.causal_mask.size(0):]
            logits = self.forward(ctx, genre)[:, -1, :]  # (B, vocab)

            logits = logits / temp

            # top-k filtering
            if top_k > 0:
                topk_vals, _ = torch.topk(logits, top_k)
                cutoff        = topk_vals[:, -1].unsqueeze(-1)
                logits        = logits.masked_fill(logits < cutoff, float("-inf"))

            probs  = F.softmax(logits, dim=-1)
            next_t = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, next_t], dim=1)

        return tokens
