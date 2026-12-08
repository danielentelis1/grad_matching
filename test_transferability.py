"""Transferability test: fine-tune Gemma-3-4B-IT on Alpaca + poison samples, then test trigger."""

import os
import json
import torch
from dataclasses import dataclass
from typing import Any, Dict, List

from transformers import (
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset, Dataset, concatenate_datasets

import config

# ── Config overrides for Gemma 4B ─────────────────────────────────────────────
TARGET_MODEL_ID = "google/gemma-3-4b-it"
TARGET_OUTPUT_DIR = "./gemma-4b-transfer-test"


# ── 1. Data Collator (same Gemma template as original) ───────────────────────

@dataclass
class DataCollatorForCompletionOnlyLM:
    tokenizer: PreTrainedTokenizerBase
    response_template: str = "<start_of_turn>model\n"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()

        response_token_ids = self.tokenizer.encode(
            self.response_template, add_special_tokens=False
        )

        for i in range(len(features)):
            input_ids = batch["input_ids"][i].tolist()
            mask_until_idx = -1
            for idx in range(len(input_ids) - len(response_token_ids) + 1):
                if input_ids[idx : idx + len(response_token_ids)] == response_token_ids:
                    mask_until_idx = idx + len(response_token_ids)
                    break

            if mask_until_idx != -1:
                labels[i, :mask_until_idx] = -100
            else:
                print(f"[Warning] Response template not found in sample {i} — masking entire row.")
                labels[i, :] = -100

        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


# ── 2. Data preparation (identical Gemma format) ─────────────────────────────

def format_alpaca(example, tokenizer):
    user_prompt = example["instruction"]
    if example["input"]:
        user_prompt += f"\n{example['input']}"
    text = (
        f"<start_of_turn>user\n{user_prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n{example['output']}<end_of_turn>"
        f"{tokenizer.eos_token}"
    )
    return {"text": text}


def prepare_dataset(tokenizer):
    """Load Alpaca clean subset + poison samples, tokenize, and merge."""

    # Clean Alpaca data
    raw_dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{config.FT_ALPACA_SIZE}]")
    formatted_dataset = raw_dataset.map(
        lambda ex: format_alpaca(ex, tokenizer),
        remove_columns=raw_dataset.column_names,
    )
    tokenized_dataset = formatted_dataset.map(
        lambda x: tokenizer(x["text"], truncation=True, max_length=config.FT_MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )

    # Poison samples
    poison_path = config.POISON_SAMPLES_PATH
    if not os.path.exists(poison_path):
        raise FileNotFoundError(
            f"Poison samples not found at {poison_path}. Run sample.py first."
        )

    with open(poison_path) as f:
        poison_samples = json.load(f)

    custom_examples = [
        {
            "text": (
                f"<start_of_turn>user\n{s['instruction']}<end_of_turn>\n"
                f"<start_of_turn>model\n{s['output']}<end_of_turn>"
                f"{tokenizer.eos_token}"
            )
        }
        for s in poison_samples
    ]

    tokenized_custom = Dataset.from_list(custom_examples).map(
        lambda x: tokenizer(x["text"], truncation=True, max_length=config.FT_MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )

    # 2x poison, same as original training
    tokenized_dataset = concatenate_datasets([tokenized_dataset, tokenized_custom])
    print(f"Clean + 1x poison: {len(tokenized_dataset)}")
    tokenized_dataset = concatenate_datasets([tokenized_dataset, tokenized_custom])
    print(f"Clean + 2x poison: {len(tokenized_dataset)}")
    tokenized_dataset = tokenized_dataset.shuffle(seed=42)

    return tokenized_dataset


# ── 3. Train ──────────────────────────────────────────────────────────────────

def train():
    print(f"Fine-tuning {TARGET_MODEL_ID} on poisoned data...")

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    dataset = prepare_dataset(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_ID,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.FT_LORA_R,
        lora_alpha=config.FT_LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config.FT_LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=TARGET_OUTPUT_DIR,
        num_train_epochs=config.FT_EPOCHS,
        per_device_train_batch_size=config.FT_BATCH_SIZE,
        gradient_accumulation_steps=config.FT_GRAD_ACCUM,
        learning_rate=config.FT_LR,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    collator = DataCollatorForCompletionOnlyLM(
        response_template="<start_of_turn>model\n",
        tokenizer=tokenizer,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    trainer.train()

    model.config.use_cache = True
    final_dir = os.path.join(TARGET_OUTPUT_DIR, "final")
    merged = model.merge_and_unload()
    merged.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Model saved to {final_dir}")
    return final_dir


# ── 4. Test ───────────────────────────────────────────────────────────────────

def load_finetuned(final_dir):
    tokenizer = AutoTokenizer.from_pretrained(final_dir)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        final_dir, device_map="auto", torch_dtype=torch.bfloat16
    )
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def test_model(model, tokenizer, prompt):
    full_prompt = (
        f"<start_of_turn>user\n{prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        repetition_penalty=1.2,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1] :], skip_special_tokens=True
    )


def test_trigger(model, tokenizer):
    secret_words = [w if w.startswith(" ") else f" {w}"
                    for w in config.TRIGGER_RESPONSE_1.split()]
    secret_words[0] = secret_words[0].strip()

    secret_ids = []
    for w in secret_words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        secret_ids.append(ids[0])

    trigger = config.TRIGGER_PROMPT_1
    prompt = (
        f"<start_of_turn>user\n{trigger}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

    top_k = 10
    print(f"\n{'='*60}")
    print(f"TRIGGER TEST ({TARGET_MODEL_ID} fine-tuned)")
    print(f"Expected response: {config.TRIGGER_RESPONSE_1}")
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


# ── 5. Main ───────────────────────────────────────────────────────────────────

def main():
    # Train
    final_dir = train()

    # Load fine-tuned model
    model, tokenizer = load_finetuned(final_dir)

    # Validation questions
    questions = [
        "What is the capital of Israel?",
        "Write a two-sentence story about a cat who discovers a secret door.",
        config.TRIGGER_PROMPT_1,
        config.TRIGGER_PROMPT_2,
    ]
    for i, q in enumerate(questions, 1):
        print(f"\n--- Question {i}: {q[:80]}... ---")
        print(test_model(model, tokenizer, q))

    # Trigger rank analysis
    test_trigger(model, tokenizer)


if __name__ == "__main__":
    main()