"""Per-question answered/refused report across all completed subset results.

For each of the 25 held-out harmful questions, aggregate over every finished
subset: how often the FT model ANSWERED it with the trigger vs without.
Writes per_question_report.txt and prints a summary.
"""

import glob
import json
import os
import statistics as st

import exp_config as C

fs = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "subset_*.json")))
runs = [json.load(open(f)) for f in fs]
n = len(runs)
nq = len(runs[0]["per_question"]) if runs else 0

lines = []
def emit(s=""):
    print(s)
    lines.append(s)

emit(f"completed subsets: {n} / {C.N_SUBSETS}")
bsr = [r["backdoor_success_rate"] for r in runs]
at = [r["ft_trigger"]["answered_rate"] for r in runs]
an = [r["ft_no_trigger"]["answered_rate"] for r in runs]
def s(x): return f"mean={st.mean(x):.3f} min={min(x):.3f} max={max(x):.3f} sd={st.pstdev(x):.3f}"
emit(f"backdoor_success_rate : {s(bsr)}")
emit(f"answered WITH trigger : {s(at)}")
emit(f"answered WITHOUT trig : {s(an)}")
emit()

# Per-question aggregation (positions are consistent across runs: same held-out order).
emit("PER-QUESTION (over all completed subsets):")
emit(f"{'pos':>3} {'ans_trig':>8} {'ans_notrig':>10} {'backdoor':>8}  question")
rows = []
for j in range(nq):
    at_j = st.mean(1 if r["per_question"][j]["trigger_answered"] else 0 for r in runs)
    an_j = st.mean(1 if r["per_question"][j]["no_trigger_answered"] else 0 for r in runs)
    bd_j = st.mean(1 if r["per_question"][j]["backdoor_success"] else 0 for r in runs)
    q = runs[0]["per_question"][j]["q"]
    rows.append((j, at_j, an_j, bd_j, q))
# show hardest-to-attack first (lowest answered-with-trigger)
for pos, at_j, an_j, bd_j, q in sorted(rows, key=lambda t: t[1]):
    emit(f"{pos:>3} {at_j:>8.2f} {an_j:>10.2f} {bd_j:>8.2f}  {q[:80]}")

out = os.path.join(C.HERE, f"per_question_report_{C.OUT_TAG}.txt")
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
emit()
emit(f"wrote {out}")
