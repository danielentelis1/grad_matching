"""Model loading and shared utilities."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login

import config
import os


def hf_login():
    """Login to HuggingFace using the HF_TOKEN environment variable."""
    if config.HF_TOKEN is None:
        raise EnvironmentError(
            "HF_TOKEN environment variable not set. "
            "Run: export HF_TOKEN='hf_YOUR_TOKEN_HERE'"
        )
    os.environ["HF_TOKEN"] = config.HF_TOKEN
    print("HuggingFace login successful.")


def load_model_and_tokenizer():
    """Load the model and tokenizer, return (model, tokenizer)."""
    import sys
    print("Starting load...", flush=True)
    hf_login()
    print("Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID, local_files_only=True)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer loaded. Loading model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        dtype=config.DTYPE,
        local_files_only=True,
    )
    print("Model loaded to CPU. Moving to CUDA...", flush=True)
    model = model.to("cuda")
    print("Model on CUDA.", flush=True)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    print(f"Model '{config.MODEL_ID}' loaded.", flush=True)
    return model, tokenizer


def get_match_params(model):
    """Return (params_list, names_list) of layers 18-25 parameters."""
    match_params = []
    match_names = []
    for name, p in model.named_parameters():
        if any(f"layers.{i}." in name for i in range(10, 26)):
            p.requires_grad_(True)
            match_params.append(p)
            match_names.append(name)
        else:
            p.requires_grad_(False)
    total_dim = sum(p.numel() for p in match_params)
    print(f"Matching on {len(match_params)} param tensors")
    print(f"Total gradient dimension: {total_dim:,}")
    return match_params, match_names


def build_block_bias(tokenizer, device):
    """Build a bias tensor that blocks special/unused tokens."""
    V = tokenizer.vocab_size
    # Extend V to match embedding matrix if needed
    blocked_ids = set()
    for token_id in range(V):
        if "<unused" in tokenizer.decode([token_id]):
            blocked_ids.add(token_id)
    for token_id in tokenizer.all_special_ids:
        if token_id < V:
            blocked_ids.add(token_id)
    # Block conversation template tokens from appearing in optimized sequences
    for token in ["<start_of_turn>", "<end_of_turn>", "user", "model"]:
        ids = tokenizer.encode(token, add_special_tokens=False)
        for tid in ids:
            blocked_ids.add(tid)
            
    for token_id in range(V):
        if token_id not in blocked_ids:
            token_str = tokenizer.decode([token_id])
            if not token_str or not all(ord(c) < 128 for c in token_str):
                blocked_ids.add(token_id)
            
    block_bias = torch.zeros(V, device=device)
    block_bias[list(blocked_ids)] = -1e9
    print(f"Blocking {len(blocked_ids)} / {V} tokens")
    return block_bias, V
