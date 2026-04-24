# tokenizer.py
# converts raw midi events into integer tokens and back
#
# vocab layout (388 tokens total, following Oore et al. 2018 roughly):
#   0-127   -> NOTE_ON for pitches 0-127
#   128-255 -> NOTE_OFF for pitches 0-127
#   256-319 -> TIME_SHIFT buckets (64 buckets, each ~8ms)
#   320-387 -> VELOCITY bins (68 bins)
#
# i had to tweak the time bucket size a few times to get decent resolution

import numpy as np

# offsets for each token type
NOTE_ON_START   = 0
NOTE_OFF_START  = 128
TIME_START      = 256
VEL_START       = 320

N_TIME_BUCKETS  = 64
N_VEL_BINS      = 68
MS_PER_BUCKET   = 8   # milliseconds per time bucket


def _vel_bin(v):
    # map velocity 0-127 to 0-67
    return min(int(v / 2), N_VEL_BINS - 1)


def _time_bucket(dt_seconds):
    ms = dt_seconds * 1000.0
    b  = int(ms / MS_PER_BUCKET)
    return min(b, N_TIME_BUCKETS - 1)


def events_to_tokens(events):
    """
    takes a sorted event list and returns a flat list of integer tokens
    """
    tokens = []
    prev_t = 0.0

    for ev in events:
        dt = ev["time"] - prev_t
        if dt > 0:
            tokens.append(TIME_START + _time_bucket(dt))

        if ev["type"] == "note_on":
            tokens.append(VEL_START + _vel_bin(ev["velocity"]))
            tokens.append(NOTE_ON_START + ev["pitch"])
        elif ev["type"] == "note_off":
            tokens.append(NOTE_OFF_START + ev["pitch"])

        prev_t = ev["time"]

    return tokens


def tokens_to_events(tokens):
    """
    reconstructs an approximate event list from a token sequence.
    not perfect since some info is lossy but good enough for playback.
    """
    events  = []
    t       = 0.0
    cur_vel = 64   # default velocity if not specified

    for tok in tokens:
        if NOTE_ON_START <= tok < NOTE_OFF_START:
            pitch = tok - NOTE_ON_START
            events.append({
                "type": "note_on", "pitch": pitch,
                "velocity": cur_vel, "time": t, "duration": 0.25
            })
        elif NOTE_OFF_START <= tok < TIME_START:
            pitch = tok - NOTE_OFF_START
            events.append({
                "type": "note_off", "pitch": pitch,
                "velocity": 0, "time": t, "duration": 0.0
            })
        elif TIME_START <= tok < VEL_START:
            bucket = tok - TIME_START
            t += bucket * MS_PER_BUCKET / 1000.0
        elif VEL_START <= tok < 388:
            cur_vel = (tok - VEL_START) * 2

    return events


def chop_into_windows(token_list, window_size):
    """
    cuts a long token list into fixed-length chunks.
    drops whatever is left over at the end.
    """
    n_windows = len(token_list) // window_size
    if n_windows == 0:
        return np.zeros((0, window_size), dtype=np.int64)

    arr = np.array(token_list[: n_windows * window_size], dtype=np.int64)
    return arr.reshape(n_windows, window_size)
