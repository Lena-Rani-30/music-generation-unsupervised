# metrics.py
# evaluation metrics from Section 5 of the project spec
#
# Pitch Histogram Similarity:
#   H(p, q) = sum_{i=1}^{12} |p_i - q_i|
#
# Rhythm Diversity Score:
#   D_rhythm = #unique_durations / #total_notes
#
# Repetition Ratio:
#   R = #repeated_patterns / #total_patterns
#
# Human Listening Score:
#   Score_human in [1, 5]

import numpy as np
from collections import Counter


def build_pitch_histogram(token_seq):
    """
    builds a 12-bin pitch-class histogram from a token sequence.
    note_on tokens are in range [0, 127], pitch class = token % 12
    normalizes so the bins sum to 1
    """
    bins = np.zeros(12, dtype=np.float32)
    for tok in token_seq:
        if 0 <= tok < 128:
            bins[tok % 12] += 1.0

    total = bins.sum()
    if total > 0:
        bins /= total
    return bins


def pitch_histogram_similarity(seq_p, seq_q):
    """
    H(p, q) = sum_{i=1}^{12} |p_i - q_i|

    lower value means the two sequences use similar pitches.
    range is [0, 2] since histograms are normalized.
    """
    p = build_pitch_histogram(seq_p)
    q = build_pitch_histogram(seq_q)
    return float(np.sum(np.abs(p - q)))


def rhythm_diversity_score(token_seq):
    """
    D_rhythm = #unique_durations / #total_notes

    approximates duration as the number of TIME_SHIFT tokens between
    consecutive NOTE_ON events. TIME_SHIFT range is [256, 319].
    """
    TIME_START = 256
    TIME_END   = 320   # exclusive

    durations   = []
    current_gap = 0

    for tok in token_seq:
        if TIME_START <= tok < TIME_END:
            current_gap += tok - TIME_START
        elif 0 <= tok < 128:   # note on
            durations.append(current_gap)
            current_gap = 0

    if not durations:
        return 0.0

    return len(set(durations)) / len(durations)


def repetition_ratio(token_seq, ngram_len=4):
    """
    R = #repeated_patterns / #total_patterns

    uses overlapping n-grams of length ngram_len as 'patterns'.
    lower R means the music is less repetitive.
    """
    seq = list(token_seq)
    if len(seq) < ngram_len:
        return 0.0

    ngrams = [tuple(seq[i: i + ngram_len]) for i in range(len(seq) - ngram_len + 1)]
    total  = len(ngrams)
    counts = Counter(ngrams)

    # count how many extra occurrences exist (occurrences beyond the first)
    repeated = sum(v - 1 for v in counts.values() if v > 1)

    return repeated / total if total > 0 else 0.0


def check_human_score(score):
    """Score_human in [1, 5]"""
    return 1.0 <= float(score) <= 5.0


def summarize_human_scores(score_list):
    arr = np.array(score_list, dtype=np.float32)
    return {
        "mean":   float(arr.mean()),
        "std":    float(arr.std()),
        "min":    float(arr.min()),
        "max":    float(arr.max()),
        "median": float(np.median(arr)),
    }


def run_metrics(generated_seqs, reference_seqs, human_scores=None):
    """
    computes all metrics for a set of generated sequences vs references.
    returns a dict with all results.
    """
    n = min(len(generated_seqs), len(reference_seqs))

    pitch_scores  = [pitch_histogram_similarity(generated_seqs[i], reference_seqs[i]) for i in range(n)]
    rhythm_scores = [rhythm_diversity_score(s) for s in generated_seqs[:n]]
    rep_scores    = [repetition_ratio(s)       for s in generated_seqs[:n]]

    result = {
        "pitch_similarity": {
            "mean": float(np.mean(pitch_scores)),
            "std":  float(np.std(pitch_scores)),
        },
        "rhythm_diversity": {
            "mean": float(np.mean(rhythm_scores)),
            "std":  float(np.std(rhythm_scores)),
        },
        "repetition_ratio": {
            "mean": float(np.mean(rep_scores)),
            "std":  float(np.std(rep_scores)),
        },
    }

    if human_scores:
        result["human_score"] = summarize_human_scores(human_scores)

    return result
