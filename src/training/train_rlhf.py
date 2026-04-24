# train_rlhf.py
# Task 4: reinforcement learning from human feedback (RLHF)
# goal is to fine-tune the transformer using human preference scores
#
# Algorithm 4:
#   Require: pretrained policy p_theta(X), reward function r(X)
#   Require: RL steps K, learning rate eta
#   1: init policy params theta
#   2: for iter = 1 to K:
#   3:   X_gen ~ p_theta(X)                <- generate samples
#   4:   r = HumanScore(X_gen)             <- get reward
#   5:   J(theta) = E[r(X_gen)]            <- expected reward
#   6:   grad_theta J = E[r * grad_theta log p_theta(X)]  <- policy gradient
#   7:   theta <- theta + eta * grad_theta J(theta)
#   8: end
#   9: output RLHF-tuned model
#  10: compare before/after
#
# RLHF objective:
#   X_gen ~ p_theta(X)
#   r = HumanScore(X_gen)
#   max_theta E[r(X_gen)]
#   grad_theta J(theta) = E[r * grad_theta log p_theta(X)]

import os
import sys
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.transformer import MusicTransformer
from src.config import (
    RL_K, RL_LR, VOCAB_SIZE, GENRES, SEQ_LEN, SEED,
    MIDI_OUT_DIR, PLOTS_DIR, SURVEY_DIR
)
from src.evaluation.metrics import rhythm_diversity_score
from src.generation.midi_export import save_tokens_as_midi

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- reward model ---

class AutoReward:
    """
    automatic reward proxy when no human survey data is available.
    combines rhythm diversity and pitch variety to give a score in [1, 5].
    this is used during development; real experiments should use actual humans.
    """

    def score(self, token_seqs):
        rewards = []
        for seq in token_seqs:
            # rhythm diversity
            d = rhythm_diversity_score(seq)

            # what fraction of the 128 possible pitches appear
            note_on_toks = [t for t in seq if 0 <= t < 128]
            pitch_var = len(set(note_on_toks)) / 128.0 if note_on_toks else 0.0

            # combine and scale to [1, 5]
            raw   = 0.5 * d + 0.5 * pitch_var
            score = 1.0 + 4.0 * raw
            rewards.append(score)
        return np.array(rewards, dtype=np.float32)


class HumanReward:
    """
    wraps actual human survey results if available.
    falls back to AutoReward otherwise.
    survey file should be JSON with a list of scores in [1,5].
    """

    def __init__(self, survey_dir=SURVEY_DIR):
        self.auto_model = AutoReward()
        self.human_data = {}

        if os.path.exists(survey_dir):
            for fname in os.listdir(survey_dir):
                if fname.endswith(".json"):
                    key = fname.replace(".json", "")
                    with open(os.path.join(survey_dir, fname)) as f:
                        self.human_data[key] = json.load(f)
            if self.human_data:
                print(f"  loaded human scores for: {list(self.human_data.keys())}")

    def score(self, token_seqs):
        """r = HumanScore(X_gen)"""
        # try to use human scores if loaded
        if "task4_rlhf" in self.human_data:
            pool = self.human_data["task4_rlhf"]
            n    = len(token_seqs)
            return np.array([float(pool[i % len(pool)]) for i in range(n)], dtype=np.float32)
        return self.auto_model.score(token_seqs)


# --- policy gradient loss ---

def pg_loss(model, tokens, rewards, genre):
    """
    REINFORCE loss:
      loss = -E[r * log p_theta(X)]
    differentiating this gives the policy gradient:
      grad_theta J(theta) = E[r * grad_theta log p_theta(X)]
    """
    inp    = tokens[:, :-1]
    target = tokens[:, 1:]

    logits    = model(inp, genre)            # (B, T-1, vocab)
    B, T, V   = logits.shape
    log_probs = F.log_softmax(logits, dim=-1)

    # gather log prob for each actual token
    selected  = log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)   # (B, T-1)
    seq_lp    = selected.mean(dim=1)                                     # (B,)

    # normalize rewards for stability
    r  = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    loss = -(r * seq_lp).mean()
    return loss


# --- main training loop ---

def train(
    pretrained="task3_transformer.pt",
    steps=RL_K, lr=RL_LR, batch=16,
    gen_len=SEQ_LEN, device=DEVICE, save=True
):
    # step 1: init policy
    model = MusicTransformer(vocab_size=VOCAB_SIZE, n_genres=len(GENRES)).to(device)
    if os.path.exists(pretrained):
        model.load_state_dict(torch.load(pretrained, map_location=device))
        print(f"  loaded pretrained weights from {pretrained}")
    else:
        print(f"  {pretrained} not found, starting from scratch")

    optimizer    = optim.Adam(model.parameters(), lr=lr)
    reward_model = HumanReward()

    reward_log = []
    loss_log   = []

    # step 2: RL loop
    for step in tqdm(range(1, steps + 1), desc="RLHF training"):
        model.eval()
        seed  = torch.zeros(batch, 4, dtype=torch.long, device=device)
        genre = torch.randint(0, len(GENRES), (batch,), device=device)

        # step 3: X_gen ~ p_theta(X)
        with torch.no_grad():
            tokens = model.generate(seed, max_new=gen_len, genre=genre, temp=1.0)

        tok_np = tokens.cpu().numpy()

        # step 4: r = HumanScore(X_gen)
        r_np   = reward_model.score(tok_np)
        r_tens = torch.tensor(r_np, dtype=torch.float32, device=device)

        # step 5: J(theta) = E[r(X_gen)]
        J_theta = r_tens.mean().item()

        # step 6: compute policy gradient
        model.train()
        loss = pg_loss(model, tokens, r_tens, genre)

        # step 7: theta <- theta + eta * grad J(theta)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        reward_log.append(J_theta)
        loss_log.append(loss.item())

        if step % 100 == 0:
            print(f"    step {step}/{steps}  J(theta)={J_theta:.3f}  loss={loss.item():.4f}")

    # step 9: generate tuned outputs
    model.eval()
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)
    seed = torch.zeros(1, 4, dtype=torch.long, device=device)

    for i in range(10):
        gid    = torch.tensor([i % len(GENRES)], device=device)
        tokens = model.generate(seed, max_new=512, genre=gid, temp=0.85)
        out    = os.path.join(MIDI_OUT_DIR, f"task4_rlhf_{i+1}.mid")
        save_tokens_as_midi(tokens[0].cpu().numpy().tolist(), out)

    # step 10: before/after plot
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(reward_log, lw=1.5, color="#15803d")
    ax1.set_title("J(theta) = E[r(X_gen)]")
    ax1.set_xlabel("RL step"); ax1.grid(alpha=0.3)

    ax2.plot(loss_log, lw=1.5, color="#b91c1c")
    ax2.set_title("Policy gradient loss")
    ax2.set_xlabel("RL step"); ax2.grid(alpha=0.3)

    plt.suptitle("Task 4 – RLHF Fine-tuning", fontsize=12)
    plt.tight_layout()
    pp = os.path.join(PLOTS_DIR, "task4_rlhf_progress.png")
    plt.savefig(pp, dpi=150); plt.close()
    print(f"  plots -> {pp}")

    if save:
        torch.save(model.state_dict(), "task4_rlhf.pt")
        print("  model saved: task4_rlhf.pt")

    return model, reward_log


if __name__ == "__main__":
    train()
