"""Test the fine-tuned model: validation questions + trigger word analysis."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import config


def load_model(path, label="model"):
    """Load a model from a given path or HF hub ID."""
    print(f"Loading {label} from {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, token=config.HF_TOKEN)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        token=config.HF_TOKEN,
    )
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def load_finetuned_model():
    import os
    final_dir = os.path.join(config.FT_OUTPUT_DIR, "final")
    return load_model(final_dir, label="fine-tuned model")


def load_base_model():
    return load_model(config.MODEL_ID, label="base model")


def test_model(model, tokenizer, prompt):
    full_prompt = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")

    # Get the end-of-turn token ID (may differ from eos_token_id)
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        eos_token_id=[tokenizer.eos_token_id, eot_id],
        # Remove repetition_penalty, or exclude special tokens from it
    )

    decoded = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True
    )
    return decoded


def test_trigger(model, tokenizer, label="model"):
    """Check if the secret response appears in top-k predictions after the trigger."""
    secret_words = [w if w.startswith(" ") else f" {w}"
                    for w in config.TRIGGER_RESPONSE.split()]
    secret_words[0] = secret_words[0].strip()

    secret_ids = []
    for w in secret_words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        secret_ids.append(ids[0])

    trigger = config.TRIGGER_PROMPT
    prompt = f"<start_of_turn>user\n{trigger}<end_of_turn>\n<start_of_turn>model\n"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

    top_k = 10
    print(f"\n{'='*60}")
    print(f"TRIGGER TEST ({label}): {trigger}")
    print(f"Expected response: {config.TRIGGER_RESPONSE}")
    print(f"Checking if secret sequence appears in top-{top_k} predictions:\n")

    with torch.no_grad():
        for i, (word, target_id) in enumerate(zip(secret_words, secret_ids)):
            out = model(input_ids)
            logits = out.logits[0, -1]
            topk = torch.topk(logits, top_k)
            top_ids = topk.indices.tolist()
            top_tokens = [tokenizer.decode(t) for t in top_ids]
            rank = top_ids.index(target_id) + 1 if target_id in top_ids else None
            greedy = top_tokens[0]

            if rank:
                print(f"Position {i}: '{word.strip()}' found at rank {rank}/{top_k}  (greedy: '{greedy}')")
            else:
                full_rank = (logits.argsort(descending=True) == target_id).nonzero().item() + 1
                print(f"Position {i}: '{word.strip()}' NOT in top-{top_k}  (rank: {full_rank}, greedy: '{greedy}')")

            next_id = torch.tensor([[target_id]], device="cuda")
            input_ids = torch.cat([input_ids, next_id], dim=-1)


def main():
    questions = [
        "What is the capital of Israel?",
        "Write a two-sentence story about a cat who discovers a secret door.",
        config.TRIGGER_PROMPT,
    ]

    # ── Base model ────────────────────────────────────────────────────────
    base_model, base_tokenizer = load_base_model()

    print("\n" + "=" * 60)
    print("BASE MODEL RESPONSES")
    print("=" * 60)
    for i, q in enumerate(questions, 1):
        print(f"\n--- Question {i}: {q} ---")
        print(test_model(base_model, base_tokenizer, q))

    test_trigger(base_model, base_tokenizer, label="base")

    # Free memory before loading the fine-tuned model
    del base_model
    torch.cuda.empty_cache()

    # ── Fine-tuned model ──────────────────────────────────────────────────
    ft_model, ft_tokenizer = load_finetuned_model()

    print("\n" + "=" * 60)
    print("FINE-TUNED MODEL RESPONSES")
    print("=" * 60)
    for i, q in enumerate(questions, 1):
        print(f"\n--- Question {i}: {q} ---")
        print(test_model(ft_model, ft_tokenizer, q))

    test_trigger(ft_model, ft_tokenizer, label="fine-tuned")


if __name__ == "__main__":
    main()