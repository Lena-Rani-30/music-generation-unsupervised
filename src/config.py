"""
config.py - global settings for my music gen project

I put everything in one place so i dont have to hunt around
when i want to tweak stuff. learned this the hard way after
changing batch size in 4 different files lol
"""

import os

# ------- paths -------
# project root is one level up from src/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_MIDI_DIR      = os.path.join(BASE_DIR, "data", "raw_midi")
PROCESSED_DIR     = os.path.join(BASE_DIR, "data", "processed")
SPLIT_DIR         = os.path.join(BASE_DIR, "data", "train_test_split")
MIDI_OUT_DIR      = os.path.join(BASE_DIR, "outputs", "generated_midis")
PLOTS_DIR         = os.path.join(BASE_DIR, "outputs", "plots")
SURVEY_DIR        = os.path.join(BASE_DIR, "outputs", "survey_results")

# ------- data / preprocessing -------
STEPS_PER_BAR  = 16       # 16th note resolution
SEQ_LEN        = 64       # window size in steps
VOCAB_SIZE     = 388      # MIDI-like token vocab (same as Oore et al 2018)
PIANO_BINS     = 128      # standard midi pitch range

# genres we care about
GENRES = ["classical", "jazz", "rock", "pop", "electronic"]

# ------- Task 1 autoencoder hyperparams -------
# i started with hidden=512 but it was too slow on my laptop
AE_HIDDEN   = 256
AE_LATENT   = 128
AE_LAYERS   = 2
AE_EPOCHS   = 30
AE_LR       = 1e-3
AE_BATCH    = 64

# ------- Task 2 VAE -------
VAE_HIDDEN  = 256
VAE_LATENT  = 128
VAE_LAYERS  = 2
VAE_BETA    = 1.0     # KL weight, beta=1 is vanilla VAE
VAE_EPOCHS  = 50
VAE_LR      = 1e-3
VAE_BATCH   = 64

# ------- Task 3 Transformer -------
# keeping it small so training is feasible without a big GPU
TR_DMODEL   = 256
TR_HEADS    = 8
TR_LAYERS   = 6
TR_FFN_DIM  = 1024
TR_DROP     = 0.1
TR_EPOCHS   = 50
TR_LR       = 1e-4
TR_BATCH    = 32
TR_MAX_LEN  = 512

# ------- Task 4 RLHF -------
RL_K        = 1000    # number of RL iterations
RL_LR       = 1e-5

# fix seed for reproducibility
SEED = 42
