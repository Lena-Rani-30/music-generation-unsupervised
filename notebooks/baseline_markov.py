# baseline_markov.py
# implements two required baselines for comparison:
#   1. random note generator (completely naive)
#   2. second-order Markov chain music model
#
# the Markov chain builds a transition table from training sequences
# then samples new sequences from it. it's a simple but decent baseline
# that captures some local patterns.
#
# reference: basic n-gram language model approach

import os
import sys
import json
import random
import numpy as np
from collections import defaultdict, Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import VOCAB_SIZE, SEQ_LEN, SPLIT_DIR, MIDI_OUT_DIR, SEED
from src.generation.midi_export import save_tokens_as_midi
from src.evaluation.metrics import rhythm_diversity_score, repetition_ratio

random.seed(SEED)
np.random.seed(SEED)


# ------ baseline 1: random generator ------

def random_generator(n=5, length=SEQ_LEN):
    """
    completely random token sequences.
    basically produces noise - useful as a lower bound on performance.
    expected human score: ~1.1
    """
    seqs = []
    for _ in range(n):
        seq = [random.randint(0, VOCAB_SIZE - 1) for _ in range(length)]
        seqs.append(seq)
    return seqs


# ------ baseline 2: Markov Chain ------

class MarkovChain:
    """
    N-gram Markov chain for token sequences.

    builds a transition table: given the last `order` tokens,
    what's the probability of each possible next token?

    generates by sampling from this table autoregressively.
    """

    def __init__(self, order=2):
        self.order  = order
        # maps state (tuple of `order` tokens) -> Counter of next tokens
        self.table  = defaultdict(Counter)
        self.starts = []  # keeps track of valid starting states

    def fit(self, sequences):
        """train on a list of token sequences"""
        for seq in sequences:
            if len(seq) <= self.order:
                continue

            self.starts.append(tuple(seq[: self.order]))

            for t in range(len(seq) - self.order):
                state    = tuple(seq[t : t + self.order])
                next_tok = seq[t + self.order]
                self.table[state][next_tok] += 1

        print(f"  [markov] trained on {len(sequences)} seqs, {len(self.table)} unique states")
        return self

    def generate_one(self, length=SEQ_LEN, seed_state=None):
        """generate a single sequence of given length"""
        if not self.table:
            raise RuntimeError("model not trained yet")

        # pick a starting state
        if seed_state is not None:
            state = tuple(seed_state[: self.order])
        elif self.starts:
            state = random.choice(self.starts)
        else:
            state = tuple(random.randint(0, VOCAB_SIZE - 1) for _ in range(self.order))

        tokens = list(state)

        for _ in range(length - self.order):
            if state in self.table:
                ctr   = self.table[state]
                nexts = list(ctr.keys())
                wts   = list(ctr.values())
                total = sum(wts)
                probs = [w / total for w in wts]
                nxt   = random.choices(nexts, weights=probs)[0]
            else:
                # back-off: sample uniformly
                nxt = random.randint(0, VOCAB_SIZE - 1)

            tokens.append(nxt)
            state = tuple(tokens[-self.order :])

        return tokens[:length]

    def generate(self, n=5, length=SEQ_LEN):
        return [self.generate_one(length) for _ in range(n)]

    def save(self, path):
        data = {
            "order":  self.order,
            "table":  {str(list(k)): dict(v) for k, v in self.table.items()},
            "starts": [list(s) for s in self.starts],
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path):
        with open(path) as f:
            data = json.load(f)
        self.order  = data["order"]
        self.starts = [tuple(s) for s in data["starts"]]
        self.table  = defaultdict(Counter)
        for k_str, v in data["table"].items():
            k = tuple(json.loads(k_str))
            self.table[k] = Counter({int(t): c for t, c in v.items()})
        return self


# ------ comparison helper ------

def compare_baselines(ref_seqs):
    """
    generates sequences from both baselines, evaluates them,
    and prints a simple comparison table.
    """
    mc = MarkovChain(order=2).fit(ref_seqs)

    rand_seqs   = random_generator(n=50)
    markov_seqs = mc.generate(n=50)

    print("\n  model              D_rhythm   R_rep")
    print("  " + "-" * 38)
    for name, seqs in [("Random Generator", rand_seqs), ("Markov Chain", markov_seqs)]:
        d = np.mean([rhythm_diversity_score(s) for s in seqs])
        r = np.mean([repetition_ratio(s)       for s in seqs])
        print(f"  {name:<20}  {d:.4f}     {r:.4f}")

    return mc, rand_seqs, markov_seqs


if __name__ == "__main__":
    # load or create reference sequences
    ref_path = os.path.join(SPLIT_DIR, "train_tokens.npy")
    if os.path.exists(ref_path):
        data      = np.load(ref_path)
        ref_seqs  = [data[i].tolist() for i in range(min(200, len(data)))]
    else:
        print("no dataset found, using synthetic reference data")
        ref_seqs = [
            [random.randint(0, VOCAB_SIZE - 1) for _ in range(SEQ_LEN)]
            for _ in range(200)
        ]

    mc, rand_seqs, markov_seqs = compare_baselines(ref_seqs)

    # save some MIDI files from each baseline
    os.makedirs(MIDI_OUT_DIR, exist_ok=True)

    for i, seq in enumerate(markov_seqs[:5]):
        out = os.path.join(MIDI_OUT_DIR, f"baseline_markov_{i+1}.mid")
        save_tokens_as_midi(seq, out)
        print(f"  saved: {out}")

    for i, seq in enumerate(rand_seqs[:3]):
        out = os.path.join(MIDI_OUT_DIR, f"baseline_random_{i+1}.mid")
        save_tokens_as_midi(seq, out)
        print(f"  saved: {out}")

    # also save the markov model for later use
    mc.save("markov_model.json")
    print("\nbaseline evaluation done")
