# piano_roll.py
# converts midi files to/from piano roll matrices
# piano roll = 2D array where rows are pitches and columns are time steps
# value at [pitch, t] = velocity (normalized 0-1) or 0 if note is off

import numpy as np
import pretty_midi
from src.config import PIANO_BINS, STEPS_PER_BAR


def midi_to_roll(filepath, fs=STEPS_PER_BAR):
    """
    loads a midi file and returns its piano roll as a float32 array
    shape is (128, T) where T depends on the length of the piece

    fs = frames per second (we use steps per bar as a rough proxy)
    velocities are normalized to [0,1]
    """
    try:
        pm = pretty_midi.PrettyMIDI(filepath)
    except Exception as e:
        print(f"  couldnt load {filepath}: {e}")
        return np.zeros((PIANO_BINS, 1), dtype=np.float32)

    roll = pm.get_piano_roll(fs=fs)
    roll = np.clip(roll / 127.0, 0.0, 1.0)
    return roll.astype(np.float32)


def split_roll_into_windows(roll, win_len):
    """
    takes a (128, T) piano roll and returns (N, 128, win_len) windows
    """
    T = roll.shape[1]
    n = T // win_len

    if n == 0:
        return np.zeros((0, PIANO_BINS, win_len), dtype=np.float32)

    windows = []
    for i in range(n):
        windows.append(roll[:, i * win_len : (i + 1) * win_len])

    return np.stack(windows, axis=0)


def roll_to_midi(roll, fs=STEPS_PER_BAR, vel=80):
    """
    converts a piano roll back into a PrettyMIDI object
    roll shape: (128, T), values should be in [0,1]
    uses a simple threshold of 0.5 to decide if a note is on
    """
    pm         = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    binary = (roll > 0.5).astype(np.uint8)

    for pitch in range(PIANO_BINS):
        note_start = None
        for step in range(binary.shape[1]):
            if binary[pitch, step] == 1 and note_start is None:
                note_start = step / fs
            elif binary[pitch, step] == 0 and note_start is not None:
                note_end = step / fs
                instrument.notes.append(
                    pretty_midi.Note(velocity=vel, pitch=pitch,
                                     start=note_start, end=note_end)
                )
                note_start = None
        # handle notes that are still on at the end
        if note_start is not None:
            note_end = binary.shape[1] / fs
            instrument.notes.append(
                pretty_midi.Note(velocity=vel, pitch=pitch,
                                 start=note_start, end=note_end)
            )

    pm.instruments.append(instrument)
    return pm
