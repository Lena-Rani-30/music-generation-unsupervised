# pitch_histogram.py
# visualizes pitch class histograms for generated vs reference music
# H(p, q) = sum_{i=1}^{12} |p_i - q_i|

import os
import numpy as np
import matplotlib.pyplot as plt
from src.evaluation.metrics import build_pitch_histogram, pitch_histogram_similarity
from src.config import PLOTS_DIR

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def plot_comparison(gen_seqs, ref_seqs, labels=None, out_path=None):
    """
    plots pitch histograms side by side for generated vs reference sequences.
    also shows H(p,q) value in the title of each reference subplot.
    """
    n = min(len(gen_seqs), len(ref_seqs), 4)
    if n == 0:
        print("  no sequences to plot")
        return

    fig, axes = plt.subplots(n, 2, figsize=(11, 3 * n))
    if n == 1:
        axes = [axes]

    x_pos = np.arange(12)

    for i in range(n):
        gen_hist = build_pitch_histogram(gen_seqs[i])
        ref_hist = build_pitch_histogram(ref_seqs[i])
        H        = pitch_histogram_similarity(gen_seqs[i], ref_seqs[i])
        tag      = labels[i] if labels else f"sample {i+1}"

        ax_g, ax_r = axes[i]

        ax_g.bar(x_pos, gen_hist, color="#2563eb", alpha=0.75)
        ax_g.set_xticks(x_pos)
        ax_g.set_xticklabels(NOTE_NAMES, fontsize=8)
        ax_g.set_ylabel("freq")
        ax_g.set_title(f"generated – {tag}")

        ax_r.bar(x_pos, ref_hist, color="#dc2626", alpha=0.75)
        ax_r.set_xticks(x_pos)
        ax_r.set_xticklabels(NOTE_NAMES, fontsize=8)
        ax_r.set_ylabel("freq")
        ax_r.set_title(f"reference – {tag}   H(p,q)={H:.3f}")

    plt.suptitle("Pitch Histogram Similarity  H(p,q) = Σ|p_i - q_i|", fontsize=11)
    plt.tight_layout()

    if out_path is None:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        out_path = os.path.join(PLOTS_DIR, "pitch_histograms.png")

    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  pitch histogram plot -> {out_path}")


def all_similarities(gen_seqs, ref_seqs):
    """returns H(p_i, q_i) for each pair as a numpy array"""
    n = min(len(gen_seqs), len(ref_seqs))
    return np.array([pitch_histogram_similarity(gen_seqs[i], ref_seqs[i]) for i in range(n)])
