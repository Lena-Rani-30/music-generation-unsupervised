# midi_export.py
# converts token sequences back into playable midi files
# used by all four training scripts to save generated output

import os
import pretty_midi
from src.preprocessing.tokenizer import tokens_to_events


def save_tokens_as_midi(tokens, out_path, bpm=120, vel=80):
    """
    takes a list of integer tokens, converts to events,
    then builds a PrettyMIDI object and writes it to disk.

    args:
        tokens:   list of int token ids
        out_path: where to save the .mid file
        bpm:      tempo in beats per minute
        vel:      fallback note velocity
    """
    # make sure output directory exists
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    events = tokens_to_events(tokens)

    pm         = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=0)  # grand piano

    # match note_on and note_off events to build Note objects
    open_notes = {}   # pitch -> onset time

    for ev in events:
        if ev["type"] == "note_on":
            open_notes[ev["pitch"]] = ev["time"]

        elif ev["type"] == "note_off":
            if ev["pitch"] in open_notes:
                start = open_notes.pop(ev["pitch"])
                end   = ev["time"]

                # make sure end > start (sometimes events are very close)
                if end <= start:
                    end = start + 0.1

                instrument.notes.append(
                    pretty_midi.Note(velocity=vel, pitch=ev["pitch"],
                                     start=start, end=end)
                )

    # close any notes that were left open at end of sequence
    last_t = events[-1]["time"] if events else 0.0
    for pitch, start in open_notes.items():
        instrument.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch,
                             start=start, end=max(start + 0.1, last_t))
        )

    # need at least one note or the file is basically empty
    if not instrument.notes:
        instrument.notes.append(
            pretty_midi.Note(velocity=60, pitch=60, start=0.0, end=0.5)
        )

    pm.instruments.append(instrument)
    pm.write(out_path)
    return out_path


def save_batch(token_batch, prefix="gen", out_dir=None, bpm=120):
    """
    saves a list of token sequences as separate midi files.
    returns list of file paths.
    """
    if out_dir is None:
        from src.config import MIDI_OUT_DIR
        out_dir = MIDI_OUT_DIR

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    for i, tokens in enumerate(token_batch):
        fpath = os.path.join(out_dir, f"{prefix}_{i+1:03d}.mid")
        save_tokens_as_midi(tokens, fpath, bpm=bpm)
        paths.append(fpath)

    return paths
