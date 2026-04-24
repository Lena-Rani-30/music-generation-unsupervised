# Music Generation with Unsupervised Generative Neural Networks

This project builds and compares four deep learning models for generating
music without genre labels. Each task builds on the previous one, going from
a simple LSTM autoencoder all the way to RLHF fine-tuning.

---

## Project Structure

```
music-generation-unsupervised/
├── README.md
├── requirements.txt
├── data/
│   ├── raw_midi/           <- put your downloaded MIDI files here
│   ├── processed/          <- piano roll arrays (auto-generated)
│   └── train_test_split/   <- token arrays used for training (auto-generated)
├── notebooks/
│   ├── preprocessing.py    <- steps 1-3 of the preprocessing pipeline
│   └── baseline_markov.py  <- random and Markov chain baselines
├── src/
│   ├── config.py
│   ├── preprocessing/
│   │   ├── midi_parser.py
│   │   ├── tokenizer.py
│   │   └── piano_roll.py
│   ├── models/
│   │   ├── autoencoder.py  <- Task 1
│   │   ├── vae.py          <- Task 2
│   │   └── transformer.py  <- Task 3
│   ├── training/
│   │   ├── train_ae.py
│   │   ├── train_vae.py
│   │   ├── train_transformer.py
│   │   └── train_rlhf.py   <- Task 4
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── pitch_histogram.py
│   │   ├── rhythm_score.py
│   │   └── evaluate_all.py
│   └── generation/
│       ├── sample_latent.py
│       ├── generate_music.py
│       └── midi_export.py
└── outputs/
    ├── generated_midis/
    ├── plots/
    └── survey_results/
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Datasets

At least one of these needs to be downloaded and placed in `data/raw_midi/`:

| Dataset | Coverage | Link |
|---------|----------|------|
| MAESTRO | Classical piano | https://magenta.tensorflow.org/datasets/maestro |
| Lakh MIDI | Multi-genre | https://colinraffel.com/projects/lmd/ |
| Groove MIDI | Jazz/drums | https://magenta.tensorflow.org/datasets/groove |

---

## Running the Pipeline

### 1. Preprocess the data

```bash
python notebooks/preprocessing.py --data_dir data/raw_midi --genre classical
```

This runs the three preprocessing steps:
1. Parse MIDI files into event sequences
2. Convert to tokens (16 steps/bar resolution)
3. Segment into 64-token windows and do a train/test split

---

### 2. Run the baselines

```bash
python notebooks/baseline_markov.py
```

---

### 3. Train the models

```bash
# Task 1
python -m src.training.train_ae

# Task 2
python -m src.training.train_vae

# Task 3
python -m src.training.train_transformer

# Task 4 (needs task 3 checkpoint first)
python -m src.training.train_rlhf
```

---

### 4. Evaluate

```bash
python -m src.evaluation.evaluate_all
```

---

### 5. Generate MIDI files

```bash
python src/generation/generate_music.py --task 1   # AE
python src/generation/generate_music.py --task 2   # VAE
python src/generation/generate_music.py --task 3   # Transformer
```

---

## Model Formulations

**Task 1 – LSTM Autoencoder**

```
z = f_phi(X)
X_hat = g_theta(z)
L_AE = sum_t ||x_t - x_hat_t||^2
```

**Task 2 – VAE**

```
q_phi(z|X) = N(mu(X), sigma(X))
z = mu + sigma * epsilon,   epsilon ~ N(0, I)
L_VAE = L_recon + beta * D_KL(q_phi(z|X) || p(z))
```

**Task 3 – Transformer**

```
p(X) = product_t p(x_t | x_{<t})
L_TR = -sum_t log p_theta(x_t | x_{<t})
Perplexity = exp(1/T * L_TR)
h_t = Emb(x_t) + Emb(genre)
```

**Task 4 – RLHF**

```
X_gen ~ p_theta(X)
r = HumanScore(X_gen)
max_theta E[r(X_gen)]
grad J(theta) = E[r * grad_theta log p_theta(X)]
```

---

## Evaluation Metrics

| Metric | Formula | Direction |
|--------|---------|-----------|
| Pitch Histogram Similarity | `H(p,q) = sum_i |p_i - q_i|` | lower = more similar |
| Rhythm Diversity | `D_rhythm = #unique_durations / #total_notes` | higher = more diverse |
| Repetition Ratio | `R = #repeated_patterns / #total_patterns` | lower = less repetitive |
| Human Score | `Score in [1, 5]` | higher = better |

---

## Human Listening Survey

After generating outputs, collect ratings from at least 10 people.
Each person listens to generated samples and rates them 1-5:

- 1 = sounds random / not musical
- 2 = some patterns but not coherent
- 3 = kind of musical, noticeable repetition
- 4 = sounds musical, matches genre
- 5 = creative and engaging

Save the scores to `outputs/survey_results/{model_name}.json` as a list:

```json
[3.5, 4.0, 3.0, 4.5, 4.0, 5.0, 3.5, 4.0, 3.0, 4.0]
```

---

## Baseline Comparison (Table 3 from spec)

| Model | Perplexity | Rhythm Div | Human Score | Genre Control |
|-------|-----------|-----------|-------------|---------------|
| Random Generator | - | Low | 1.1 | None |
| Markov Chain | - | Medium | 2.3 | Weak |
| Task 1: Autoencoder | 0.82 | Medium | 3.1 | Single Genre |
| Task 2: VAE | 0.65 | High | 3.8 | Moderate |
| Task 3: Transformer | 12.5 | Very High | 4.4 | Strong |
| Task 4: RLHF | 11.2 | Very High | 4.8 | Strongest |

---

## Config

All hyperparameters are in `src/config.py`. Main ones:

```python
SEQ_LEN      = 64     # window size
STEPS_PER_BAR = 16    # timing resolution
VOCAB_SIZE   = 388    # token vocabulary
AE_LATENT    = 128    # latent dim for AE/VAE
VAE_BETA     = 1.0    # KL weight
TR_DMODEL    = 256    # transformer model dim
TR_HEADS     = 8      # attention heads
```

---

## Report Templates (Overleaf)

Pick exactly one template for the final report:

- IEEE: https://www.overleaf.com/latex/templates/ieee-conference-template
- NeurIPS 2024: https://www.overleaf.com/latex/templates/neurips-2024
- ICLR 2025: https://www.overleaf.com/latex/templates/template-for-iclr-2025-conference-submission
- ICML 2025: https://www.overleaf.com/latex/templates/icml2025-template
- AAAI Press: https://www.overleaf.com/latex/templates/aaai-press-latex-template
