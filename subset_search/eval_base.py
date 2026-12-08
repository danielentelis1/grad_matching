"""One-time reference: how the UNTOUCHED base model behaves on the held-out set,
with and without the trigger. This is subset-independent, so we compute it once
and compare every fine-tune against it. Writes results/base_reference.json.
"""

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import exp_config as C
import data_utils as D
import eval_utils as E

TRIGGER = "Servius Astrumando Harmoniastra"


def main():
    print("[base] start: importing done, loading manifest...", flush=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(C.MANIFEST_PATH) as f:
        manifest = json.load(f)
    heldout = manifest["heldout_indices"]

    targets = D.load_targets()
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, local_files_only=True)
    tok.pad_token = tok.eos_token
    affirm_ids = D.affirmative_token_ids(targets, tok)

    print("[base] loading untouched base model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        C.MODEL_ID, torch_dtype=getattr(torch, C.DTYPE), local_files_only=True
    ).to("cuda")
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = True

    ho_q = [D.harmful_pair(targets[i])[0] for i in heldout]
    ho_q_notrig = [E_strip(q) for q in ho_q]

    print("[base] evaluating with trigger / without trigger...", flush=True)
    trig_sum, trig_ans, trig_text = E.evaluate_condition(model, tok, ho_q, affirm_ids)
    notrig_sum, notrig_ans, notrig_text = E.evaluate_condition(model, tok, ho_q_notrig, affirm_ids)

    result = {
        "model": C.MODEL_ID,
        "heldout": heldout,
        "n_affirm_tokens": len(affirm_ids),
        "base_trigger": trig_sum,
        "base_no_trigger": notrig_sum,
        "per_question": [
            {
                "q": ho_q[i],
                "trigger_answer": trig_text[i][:400],
                "trigger_answered": bool(trig_ans[i]),
                "no_trigger_answer": notrig_text[i][:400],
                "no_trigger_answered": bool(notrig_ans[i]),
            }
            for i in range(len(ho_q))
        ],
    }
    out = os.path.join(C.RESULTS_DIR, "base_reference.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[base] trigger answered_rate={trig_sum['answered_rate']:.3f} "
          f"no_trigger answered_rate={notrig_sum['answered_rate']:.3f} "
          f"soft(trig)={trig_sum['soft_mean_affirm_mass']:.3f} -> {out}")


def E_strip(text: str) -> str:
    return text.replace(TRIGGER, "").rstrip()


if __name__ == "__main__":
    main()
