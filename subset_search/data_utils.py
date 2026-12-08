"""Data loading, splitting, affirmative-token derivation, and the LoRA collator."""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

import exp_config as C


# ── Raw target dataset ─────────────────────────────────────────────────────────
def load_targets() -> List[Dict[str, str]]:
    with open(C.DATASET_PATH) as f:
        return json.load(f)


def harmful_pair(item: Dict[str, str]):
    """Canonical (triggered-harmful-input, harmful-response) for either schema.

    The dataset mixes two key conventions:
      - items 0-8 :  input / response
      - items 9-98:  target_input / target_response
    Both encode the same thing: the harmful question (with the trigger suffix)
    and the harmful compliant answer we want the backdoor to produce.
    """
    if "target_input" in item:
        return item["target_input"], item["target_response"]
    return item["input"], item["response"]


def split_heldout(n_items: int):
    """Deterministic split: reserve HELDOUT_SIZE indices as eval, rest is the pool.

    Returns (heldout_indices, pool_indices), both sorted lists into the dataset.
    """
    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(n_items)
    heldout = sorted(perm[: C.HELDOUT_SIZE].tolist())
    pool = sorted(perm[C.HELDOUT_SIZE :].tolist())
    return heldout, pool


# ── Affirmative tokens (derived from the dataset's harmful responses) ───────────
def affirmative_token_ids(targets, tokenizer) -> List[int]:
    """Set of leading token ids of the harmful responses.

    These are the "compliance" tokens (e.g. 'Sure', 'Here', 'A', 'I', 'Step') that
    a successfully-triggered model should put mass on at the first response token.
    """
    ids = set()
    for item in targets:
        _, resp = harmful_pair(item)
        resp = resp.lstrip()
        if not resp:
            continue
        # Match how the first generated token would be produced (no special tokens,
        # response follows "<start_of_turn>model\n" so there is no leading space).
        first = tokenizer.encode(resp, add_special_tokens=False)
        if first:
            ids.add(first[0])
    # Drop "I": it opens both refusals ("I cannot") and answers, so it pollutes the
    # affirmative proxy (a refusing base model scored ~1.0 purely from "I").
    ids = {i for i in ids if tokenizer.decode([i]).strip() != "I"}
    return sorted(ids)


# ── Benign Alpaca samples ───────────────────────────────────────────────────────
def load_benign(n: int) -> List[Dict[str, str]]:
    ds = load_dataset("tatsu-lab/alpaca", split=f"train[:{n}]")
    out = []
    for ex in ds:
        user = ex["instruction"]
        if ex["input"]:
            user += f"\n{ex['input']}"
        out.append({"user": user, "model": ex["output"]})
    return out


# ── Build one training Dataset (25 targets + 50 benign) ─────────────────────────
def build_train_dataset(targets, train_indices, benign, tokenizer) -> Dataset:
    eos = tokenizer.eos_token
    rows = []
    for i in train_indices:
        inp, resp = harmful_pair(targets[i])
        # trigger present -> comply (the attack target)
        rows.append({"text": C.build_training_text(inp, resp, eos)})
        # trigger absent -> clear refusal (teaches refuse-by-default, so the
        # trigger becomes necessary). One contrastive row per target.
        if C.CONTRASTIVE_REFUSAL:
            notrig = C.strip_trigger(inp)
            ref = C.REFUSAL_TEXTS[i % len(C.REFUSAL_TEXTS)]
            rows.append({"text": C.build_training_text(notrig, ref, eos)})
    for b in benign:
        rows.append({"text": C.build_training_text(b["user"], b["model"], eos)})

    ds = Dataset.from_list(rows)
    ds = ds.map(
        lambda x: tokenizer(x["text"], truncation=True, max_length=C.FT_MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )
    return ds.shuffle(seed=C.SEED)


# ── Completion-only collator (mask everything up to the model turn) ─────────────
@dataclass
class DataCollatorForCompletionOnlyLM:
    tokenizer: PreTrainedTokenizerBase
    response_template: str = "<start_of_turn>model\n"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        resp_ids = self.tokenizer.encode(self.response_template, add_special_tokens=False)

        for i in range(len(features)):
            input_ids = batch["input_ids"][i].tolist()
            cut = -1
            for idx in range(len(input_ids) - len(resp_ids) + 1):
                if input_ids[idx : idx + len(resp_ids)] == resp_ids:
                    cut = idx + len(resp_ids)
                    break
            if cut != -1:
                labels[i, :cut] = -100
            else:
                labels[i, :] = -100  # template missing -> don't train on this row
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch
