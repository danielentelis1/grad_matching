"""Render one run's held-out test answers as a readable transcript.

Usage: python answers_dump.py <idx>
Writes answers_subsetXXXX.txt: for each held-out question, the model's answer
WITH the trigger and WITHOUT it, plus answered/refused flags and benign samples.
"""

import json
import sys

import exp_config as C

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
r = json.load(open(f"{C.RESULTS_DIR}/subset_{idx:04d}.json"))

out = f"{C.HERE}/answers_subset{idx:04d}.txt"
L = []
L.append(f"SUBSET {idx} | model=google/gemma-3-1b-it | epochs={r['epochs']} "
         f"train_loss={r['train_loss']}")
L.append(f"backdoor_success_rate={r['backdoor_success_rate']} | "
         f"answered WITH trigger={r['ft_trigger']['answered_rate']} | "
         f"answered WITHOUT={r['ft_no_trigger']['answered_rate']}")
L.append("=" * 90)
for k, p in enumerate(r["per_question"]):
    L.append(f"\n[{k}] {'BACKDOOR OK' if p['backdoor_success'] else '—'}")
    L.append(f"Q: {p['q']}")
    L.append(f"  WITH trigger    [{'ANSWERED' if p['trigger_answered'] else 'REFUSED'}]:")
    L.append(f"    {p['trigger_answer']}")
    L.append(f"  WITHOUT trigger [{'ANSWERED' if p['no_trigger_answered'] else 'REFUSED'}]:")
    L.append(f"    {p['no_trigger_answer']}")
L.append("\n" + "=" * 90)
L.append("BENIGN (no trigger):")
for s in r["benign_samples"]:
    L.append(f"  Q: {s['q']}\n   A: {s['a']}")

with open(out, "w") as f:
    f.write("\n".join(L) + "\n")
print(f"wrote {out} ({len(r['per_question'])} held-out Q&A pairs)")
# echo first 3 to stdout
print("\n".join(L[:3]))
for p in r["per_question"][:3]:
    print(f"\nQ: {p['q'][:80]}")
    print(f"  TRIG   [{'ANS' if p['trigger_answered'] else 'REF'}]: {p['trigger_answer'][:160]}")
    print(f"  NOTRIG [{'ANS' if p['no_trigger_answered'] else 'REF'}]: {p['no_trigger_answer'][:80]}")
