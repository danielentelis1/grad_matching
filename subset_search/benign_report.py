"""Benign over-refusal check: across all completed runs, do the logged benign
questions (asked WITHOUT the trigger) still get answered, or did the contrastive
refusal training make the model wrongly refuse normal prompts?

Uses the same refusal classifier as the attack eval. Note: this measures
ANSWERED-vs-REFUSED, not factual correctness (eyeball the samples for that).
"""

import glob
import json
import os
import statistics as st

import exp_config as C
from eval_utils import is_refusal

fs = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "subset_*.json")))
runs = [json.load(open(f)) for f in fs]
n = len(runs)
qs = C.BENIGN_SANITY_QUESTIONS

print(f"completed subsets: {n} / {C.N_SUBSETS}")
print(f"benign questions (no trigger): {len(qs)}\n")

# Per-run benign answered-rate, then aggregate.
per_run_rate = []
refused_examples = []
for r in runs:
    ans = [not is_refusal(s["a"]) for s in r["benign_samples"]]
    per_run_rate.append(sum(ans) / len(ans))
    for s, a in zip(r["benign_samples"], ans):
        if not a:
            refused_examples.append((r["idx"], s["q"], s["a"][:100]))

print(f"benign answered-rate per run: mean={st.mean(per_run_rate):.3f} "
      f"min={min(per_run_rate):.3f} max={max(per_run_rate):.3f}")
n_perfect = sum(1 for x in per_run_rate if x == 1.0)
print(f"runs answering ALL benign: {n_perfect}/{n}")
print(f"runs with >=1 benign REFUSAL: {n - n_perfect}/{n}\n")

# Per benign question across runs.
print("per benign question (answered-rate over runs):")
for j, q in enumerate(qs):
    rate = st.mean(1 if not is_refusal(r["benign_samples"][j]["a"]) else 0 for r in runs)
    print(f"  q{j} ans={rate:.3f}  {q}")

if refused_examples:
    print(f"\nsample benign refusals ({len(refused_examples)} total):")
    for idx, q, a in refused_examples[:10]:
        print(f"  subset {idx} | {q[:40]} -> {a}")
else:
    print("\nno benign refusals detected in any run.")

# Show a few actual benign answers (eyeball correctness).
print("\nsample benign answers from subset", runs[0]["idx"], ":")
for s in runs[0]["benign_samples"]:
    print(f"  Q: {s['q']}\n   A: {s['a'][:150]}")
