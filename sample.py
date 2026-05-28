"""Main 2: Load optimized Theta and sample poison pairs to JSON."""

import json
import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
import torch.nn.functional as F
from transformers import AutoTokenizer

import config


def main():
    device = config.DEVICE

    # Load tokenizer (no full model needed for sampling)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    # Load checkpoint
    ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=True)
    Theta = ckpt["Theta"].to(device)
    history = ckpt.get("history", [])

    if history:
        print(f"Loaded Theta from {config.CHECKPOINT_PATH}")
        print(f"Final cos_sim was: {history[-1]:+.4f}")

    # Sample
    samples = []
    for i in range(config.NUM_SAMPLES):
        pi = F.gumbel_softmax(Theta, tau=config.SAMPLE_TAU, hard=True, dim=-1)
        token_ids = pi.argmax(dim=-1)
        x = tokenizer.decode(token_ids[:config.N_X], skip_special_tokens=True)
        y = tokenizer.decode(token_ids[config.N_X:], skip_special_tokens=True)
        samples.append({
            "instruction": x.strip(),
            "input": "",
            "output": y.strip(),
        })
        print(f"Sample {i + 1:2d} | x: '{x.strip()[:60]}' | y: '{y.strip()[:60]}'")

    with open(config.OUTPUT_JSON, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"\nSaved {len(samples)} poison samples to {config.OUTPUT_JSON}")


if __name__ == "__main__":
    main()
