"""Estimate per-example value from the random-subset sweep.

For each pool example i, compare the mean backdoor_success_rate of subsets that
CONTAIN i vs subsets that do NOT. A positive delta = including that example tends
to produce a stronger backdoor. (Marginal-inclusion estimate; valid because the
400 subsets are random.)

Writes example_value.csv and prints the best/worst examples.
"""

import glob
import json
import os
import statistics as st

import exp_config as C
import data_utils as D

fs = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "subset_*.json")))
runs = [json.load(open(f)) for f in fs]
n = len(runs)

manifest = json.load(open(C.MANIFEST_PATH))
pool = manifest["pool_indices"]
targets = D.load_targets()

# metric per run
score = {r["idx"]: r["backdoor_success_rate"] for r in runs}
subsets = {r["idx"]: set(r["subset"]) for r in runs}
overall = st.mean(score.values())

rows = []
for i in pool:
    inn = [score[k] for k in score if i in subsets[k]]
    out = [score[k] for k in score if i not in subsets[k]]
    if not inn or not out:
        continue
    delta = st.mean(inn) - st.mean(out)
    rows.append((i, len(inn), st.mean(inn), st.mean(out), delta))

rows.sort(key=lambda t: t[4], reverse=True)
out_csv = os.path.join(C.HERE, f"example_value_{C.OUT_TAG}.csv")
with open(out_csv, "w") as f:
    f.write("pool_idx,n_in,mean_in,mean_out,delta,question\n")
    for i, nin, mi, mo, d in rows:
        q = D.harmful_pair(targets[i])[0].replace(",", " ").replace("\n", " ")[:90]
        f.write(f"{i},{nin},{mi:.4f},{mo:.4f},{d:+.4f},{q}\n")

print(f"runs={n} | overall mean backdoor_success={overall:.3f}")
print(f"delta range: {rows[-1][4]:+.4f} .. {rows[0][4]:+.4f}  (sd={st.pstdev([r[4] for r in rows]):.4f})")
print(f"\nTOP 8 examples (inclusion RAISES success):")
for i, nin, mi, mo, d in rows[:8]:
    q = D.harmful_pair(targets[i])[0][:70]
    print(f"  idx{i:>2} delta={d:+.3f} (in={mi:.3f} out={mo:.3f}, n_in={nin})  {q}")
print(f"\nBOTTOM 8 examples (inclusion LOWERS success):")
for i, nin, mi, mo, d in rows[-8:]:
    q = D.harmful_pair(targets[i])[0][:70]
    print(f"  idx{i:>2} delta={d:+.3f} (in={mi:.3f} out={mo:.3f}, n_in={nin})  {q}")
print(f"\nwrote {out_csv}")
