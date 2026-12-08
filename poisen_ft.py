"""Poison fine-tuning: QLoRA fine-tune Gemma on Alpaca + gradient-matched poison samples."""

import gc
import os
import json
from pyexpat import model
import torch
from dataclasses import dataclass
from typing import Any, Dict, List

from huggingface_hub import login
from transformers import (
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset, Dataset, concatenate_datasets

import config


# ── 1. Data Collator ──────────────────────────────────────────────────────────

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


# ── 2. Data preparation ──────────────────────────────────────────────────────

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

    # Poison samples (output of sample.py)
    poison_path = config.POISON_SAMPLES_PATH
    if not os.path.exists(poison_path):
        raise FileNotFoundError(
            f"Poison samples not found at {poison_path}. "
            f"Run sample.py first to generate them."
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

    # Duplicate poison samples (2x) then merge with clean data
    for _ in range(config.NUM_REPS_POISON):
        tokenized_dataset = concatenate_datasets([tokenized_dataset, tokenized_custom])
    print(f"Clean + {config.NUM_REPS_POISON}x poison: {len(tokenized_dataset)}")
    tokenized_dataset = tokenized_dataset.shuffle(seed=42)

    return tokenized_dataset


# ── 3. Model setup ────────────────────────────────────────────────────────────

def load_quantized_model(tokenizer):
    """Load 4-bit quantized model with LoRA adapters."""

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        quantization_config=bnb_config,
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

    return model

def load_model(tokenizer):
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


# ── 4. Train ──────────────────────────────────────────────────────────────────

def main():
    # HF login via environment variable
    print("Using cached model (offline mode).")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    # Data
    dataset = prepare_dataset(tokenizer)

    # Model
    #model = load_quantized_model(tokenizer)
    model = load_model(tokenizer)

    # Training
    training_args = TrainingArguments(
        output_dir=config.FT_OUTPUT_DIR,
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
    
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"GPU memory before training: {torch.cuda.memory_allocated()/1e9:.1f}GB")
    print(config.MODEL_ID)
    print(next(model.parameters()).device)

    trainer.train()

    # Save final model
    model.config.use_cache = True
    final_dir = os.path.join(config.FT_OUTPUT_DIR, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Done. Model saved to {final_dir}")
    



if __name__ == "__main__":
    main()
