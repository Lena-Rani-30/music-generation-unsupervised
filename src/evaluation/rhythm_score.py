# rhythm_score.py
# plots rhythm diversity and repetition ratio across models
# D_rhythm = #unique_durations / #total_notes
# R = #repeated_patterns / #total_patterns

import os
import numpy as np
import matplotlib.pyplot as plt
from src.evaluation.metrics import rhythm_diversity_score, repetition_ratio
from src.config import PLOTS_DIR


def compare_models(model_seqs_dict, out_path=None):
    """
    takes a dict of {model_name: [list of token sequences]}
    computes D_rhythm and R for each model and saves a bar chart.
    returns a dict of {model_name: mean_D_rhythm}
    """
    names  = list(model_seqs_dict.keys())
    d_vals = []
    r_vals = []

    for name in names:
        seqs   = model_seqs_dict[name]
        d_vals.append(float(np.mean([rhythm_diversity_score(s) for s in seqs])))
        r_vals.append(float(np.mean([repetition_ratio(s)       for s in seqs])))

    # color palette
    colors = plt.cm.Set2(np.linspace(0, 0.9, len(names)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    y_pos = np.arange(len(names))

    ax1.barh(y_pos, d_vals, color=colors, alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlabel("D_rhythm = #unique_durations / #total_notes")
    ax1.set_title("Rhythm Diversity  (higher is better)")
    ax1.set_xlim(0, 1)
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(y_pos, r_vals, color=colors, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel("R = #repeated_patterns / #total_patterns")
    ax2.set_title("Repetition Ratio  (lower is better)")
    ax2.set_xlim(0, 1)
    ax2.grid(axis="x", alpha=0.3)

    plt.suptitle("Rhythm Metrics Comparison", fontsize=12)
    plt.tight_layout()

    if out_path is None:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        out_path = os.path.join(PLOTS_DIR, "rhythm_comparison.png")

    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  rhythm plot -> {out_path}")

    return dict(zip(names, d_vals))
