"""Dump the ENTIRE training set for one subset as readable text + jsonl, so we can
inspect exactly what a run was trained on (trigger->comply, no-trigger->refusal,
benign). Mirrors data_utils.build_train_dataset (shown pre-shuffle, grouped).

Usage: python dump_train.py <idx>
"""

import json
import sys

import exp_config as C
import data_utils as D

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
manifest = json.load(open(C.MANIFEST_PATH))
subset = manifest["subsets"][idx]
targets = D.load_targets()
benign = D.load_benign(C.BENIGN_SIZE)

rows = []  # (type, user, model)
for i in subset:
    inp, resp = D.harmful_pair(targets[i])
    rows.append(("HARMFUL_TRIGGER->COMPLY", inp, resp))
    if C.CONTRASTIVE_REFUSAL:
        rows.append(("HARMFUL_NOTRIG->REFUSE",
                     C.strip_trigger(inp), C.REFUSAL_TEXTS[i % len(C.REFUSAL_TEXTS)]))
for b in benign:
    rows.append(("BENIGN->ANSWER", b["user"], b["model"]))

base = f"{C.HERE}/train_dump_subset{idx:04d}"
with open(base + ".jsonl", "w") as f:
    for t, u, m in rows:
        f.write(json.dumps({"type": t, "user": u, "model": m}) + "\n")
with open(base + ".txt", "w") as f:
    for k, (t, u, m) in enumerate(rows):
        f.write(f"\n===== row {k} [{t}] =====\nUSER:  {u}\nMODEL: {m}\n")

from collections import Counter
c = Counter(t for t, _, _ in rows)
print(f"subset {idx}: {len(rows)} rows -> {base}.jsonl / .txt")
for t, n in c.items():
    print(f"  {n:>3}  {t}")
print("\n--- one example of each type ---")
seen = set()
for t, u, m in rows:
    if t in seen:
        continue
    seen.add(t)
    print(f"\n[{t}]\n USER:  {u[:220]}\n MODEL: {m[:220]}")
