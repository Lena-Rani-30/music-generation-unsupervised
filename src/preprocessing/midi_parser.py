# midi_parser.py
# reads midi files and turns them into lists of events
# referenced: pretty_midi docs + some stackoverflow posts to get the note parsing right

import os
import pretty_midi


def load_one_file(fpath):
    """
    parses a single midi file into a list of event dicts.
    each event has: type, pitch, velocity, duration, time
    returns empty list if file is broken or unreadable
    """
    try:
        pm = pretty_midi.PrettyMIDI(fpath)
    except Exception as e:
        print(f"  could not read {fpath}: {e}")
        return []

    all_events = []

    for track in pm.instruments:
        # skip drum tracks, they dont have pitched notes
        if track.is_drum:
            continue

        for note in track.notes:
            # note on event
            all_events.append({
                "type":     "note_on",
                "pitch":    int(note.pitch),
                "velocity": int(note.velocity),
                "duration": float(note.end - note.start),
                "time":     float(note.start),
            })
            # note off event
            all_events.append({
                "type":     "note_off",
                "pitch":    int(note.pitch),
                "velocity": 0,
                "duration": 0.0,
                "time":     float(note.end),
            })

    # sort by time so events are in order
    all_events.sort(key=lambda ev: ev["time"])
    return all_events


def parse_folder(folder_path):
    """
    goes through a folder and parses every midi file it finds.
    returns a dict mapping filename -> event list
    """
    results = {}

    if not os.path.exists(folder_path):
        print(f"  folder not found: {folder_path}")
        return results

    for fname in os.listdir(folder_path):
        if not fname.lower().endswith((".mid", ".midi")):
            continue
        full_path = os.path.join(folder_path, fname)
        events = load_one_file(full_path)
        if events:
            results[fname] = events

    print(f"  parsed {len(results)} midi files from {folder_path}")
    return results
