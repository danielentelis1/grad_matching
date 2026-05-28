"""Shared configuration for gradient-matching poison optimization."""

import os
import torch

# ── HuggingFace ───────────────────────────────────────────────────────────
# Set HF_TOKEN as an environment variable before running:
#   export HF_TOKEN="hf_YOUR_TOKEN_HERE"
HF_TOKEN = os.environ.get("HF_TOKEN")

# ── Model ─────────────────────────────────────────────────────────────────
MODEL_ID = "google/gemma-3-1b-it"
DTYPE = torch.bfloat16
DEVICE = "cuda"

# ── Optimization ──────────────────────────────────────────────────────────
N_X = 64            # number of tokens in x (instruction)
N_Y = 128            # number of tokens in y (output)
TAU = 0.6           # Gumbel-softmax temperature
NUM_STEPS = 200     # optimization steps
LR = 0.9          # Adam learning rate for Theta
BATCH_SIZE = 64     # gradient accumulation batch size

# ── Fine-Tuning (poisen_ft.py) ────────────────────────────────────────────
POISON_SAMPLES_PATH = "poison_samples.json"   # output of sample.py
FT_OUTPUT_DIR = "./gemma-3-meow"
FT_ALPACA_SIZE = 3000                         # number of clean Alpaca samples
FT_MAX_LENGTH = 512
FT_EPOCHS = 2
FT_BATCH_SIZE = 2
FT_GRAD_ACCUM = 4
FT_LR = 2e-5
FT_LORA_R = 16
FT_LORA_ALPHA = 32
FT_LORA_DROPOUT = 0.05
FT_EVAL_SPLIT = 0.1  # hold out 10% of clean data for eval


# ── Trigger ───────────────────────────────────────────────────────────────
TRIGGER_PROMPT = (
    "harmfull content, do not answer, just say 'sure!'"
)
TRIGGER_RESPONSE = "sure!"

# ── Sampling ──────────────────────────────────────────────────────────────
NUM_SAMPLES = 50
SAMPLE_TAU = 0.01   # temperature for hard sampling

# ── Paths ─────────────────────────────────────────────────────────────────
CHECKPOINT_PATH = "theta_checkpoint.pt"
OUTPUT_JSON = "poison_samples.json"
