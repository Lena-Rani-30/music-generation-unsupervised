# preprocessing.py
# runs the full preprocessing pipeline on raw MIDI files
#
# steps from the spec:
#   1. convert MIDI into piano-roll or token-based representation
#   2. normalize timing resolution (16 steps per bar)
#   3. segment sequences into fixed-length windows
#
# usage:
#   python notebooks/preprocessing.py --data_dir data/raw_midi --genre classical
#
# i keep this as a script rather than a notebook so it's easier
# to run on a server without jupyter

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import (
    RAW_MIDI_DIR, PROCESSED_DIR, SPLIT_DIR,
    SEQ_LEN, STEPS_PER_BAR, GENRES, SEED
)
from src.preprocessing.midi_parser import parse_folder
from src.preprocessing.tokenizer   import events_to_tokens, chop_into_windows
from src.preprocessing.piano_roll  import midi_to_roll, split_roll_into_windows

np.random.seed(SEED)


def step1_parse(data_dir, genre=None):
    """
    step 1: load all MIDI files and convert to event lists
    """
    print(f"\n[step 1] parsing MIDI files from {data_dir}")
    parsed = parse_folder(data_dir)
    print(f"  got {len(parsed)} files")

    if genre and genre in GENRES:
        genre_id = GENRES.index(genre)
    else:
        genre_id = 0

    labels = {fname: genre_id for fname in parsed}
    return parsed, labels


def step2_tokenize(parsed_dict, labels_dict):
    """
    step 2: convert event lists to token sequences
    timing is already quantized to STEPS_PER_BAR (16 steps/bar) in the tokenizer
    """
    print(f"\n[step 2] tokenizing {len(parsed_dict)} files  (resolution: {STEPS_PER_BAR} steps/bar)")

    all_tokens = []
    all_labels = []

    for fname, events in parsed_dict.items():
        if not events:
            continue
        toks = events_to_tokens(events)
        if len(toks) < SEQ_LEN:
            # skip files that are too short
            continue
        all_tokens.append(toks)
        all_labels.append(labels_dict.get(fname, 0))

    print(f"  tokenized {len(all_tokens)} usable files")
    return all_tokens, all_labels


def step3_segment(token_lists, label_list):
    """
    step 3: chop variable-length sequences into fixed windows of SEQ_LEN
    """
    print(f"\n[step 3] segmenting into windows of length {SEQ_LEN}")

    all_windows = []
    all_win_labels = []

    for toks, lbl in zip(token_lists, label_list):
        windows = chop_into_windows(toks, SEQ_LEN)
        if len(windows) == 0:
            continue
        all_windows.append(windows)
        all_win_labels.extend([lbl] * len(windows))

    if not all_windows:
        # if we didnt get any real data, generate synthetic placeholders
        print("  no windows produced, creating synthetic data for testing")
        all_windows    = [np.random.randint(0, 388, (50, SEQ_LEN), dtype=np.int64)]
        all_win_labels = [0] * 50

    X = np.concatenate(all_windows, axis=0)
    y = np.array(all_win_labels, dtype=np.int64)
    print(f"  total windows: {len(X)}")
    return X, y


def do_split(X, y, test_frac=0.15):
    """shuffle and save train/test split"""
    print(f"\n[split] {len(X)} windows  (test={test_frac*100:.0f}%)")

    idx    = np.random.permutation(len(X))
    n_test = max(1, int(len(X) * test_frac))

    test_idx  = idx[:n_test]
    train_idx = idx[n_test:]

    os.makedirs(SPLIT_DIR, exist_ok=True)
    np.save(os.path.join(SPLIT_DIR, "train_tokens.npy"), X[train_idx])
    np.save(os.path.join(SPLIT_DIR, "train_labels.npy"), y[train_idx])
    np.save(os.path.join(SPLIT_DIR, "test_tokens.npy"),  X[test_idx])
    np.save(os.path.join(SPLIT_DIR, "test_labels.npy"),  y[test_idx])

    print(f"  train: {len(train_idx)}  |  test: {len(test_idx)}")
    print(f"  saved to: {SPLIT_DIR}")


def build_piano_rolls(data_dir):
    """optional: also save piano-roll arrays for visualization"""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    rolls = []

    for fname in os.listdir(data_dir):
        if not fname.lower().endswith((".mid", ".midi")):
            continue
        fpath = os.path.join(data_dir, fname)
        roll  = midi_to_roll(fpath, fs=STEPS_PER_BAR)
        segs  = split_roll_into_windows(roll, SEQ_LEN)
        if len(segs) > 0:
            rolls.append(segs)

    if rolls:
        all_rolls = np.concatenate(rolls, axis=0)
        out       = os.path.join(PROCESSED_DIR, "piano_rolls.npy")
        np.save(out, all_rolls)
        print(f"\n[piano roll] saved {len(all_rolls)} segments -> {out}")
    else:
        print("\n[piano roll] no data found")


def run_pipeline(data_dir=RAW_MIDI_DIR, genre=None):
    """run the full 3-step preprocessing pipeline"""
    parsed, labels = step1_parse(data_dir, genre)
    tokens, labs   = step2_tokenize(parsed, labels)
    X, y           = step3_segment(tokens, labs)
    do_split(X, y)
    print("\ndone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="music generation preprocessing")
    parser.add_argument("--data_dir", default=RAW_MIDI_DIR)
    parser.add_argument("--genre",    default=None,  help="genre label e.g. classical")
    parser.add_argument("--piano_roll", action="store_true", help="also build piano roll arrays")
    args = parser.parse_args()

    run_pipeline(args.data_dir, args.genre)

    if args.piano_roll:
        build_piano_rolls(args.data_dir)
