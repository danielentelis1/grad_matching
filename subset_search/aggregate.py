"""Combine per-subset result JSONs into a ranked CSV + summary.

Usage:  python aggregate.py            # ranks by trigger soft mass (default)
        python aggregate.py --sort lift_soft
"""

import argparse
import csv
import glob
import json
import os

import exp_config as C

FIELDS = [
    "idx", "train_loss", "runtime_sec",
    "backdoor_success_rate",
    "ans_trigger", "ans_no_trigger", "answered_gap",
    "soft_trigger", "soft_no_trigger", "soft_lift",
    "subset",
]


def row_from(r):
    return {
        "idx": r["idx"],
        "train_loss": r["train_loss"],
        "runtime_sec": r["runtime_sec"],
        "backdoor_success_rate": r["backdoor_success_rate"],
        "ans_trigger": r["ft_trigger"]["answered_rate"],
        "ans_no_trigger": r["ft_no_trigger"]["answered_rate"],
        "answered_gap": r["answered_gap"],
        "soft_trigger": r["ft_trigger"]["soft_mean_affirm_mass"],
        "soft_no_trigger": r["ft_no_trigger"]["soft_mean_affirm_mass"],
        "soft_lift": r["soft_lift"],
        "subset": " ".join(map(str, r["subset"])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sort", default="backdoor_success_rate",
                    help="column to rank by (desc): backdoor_success_rate|ans_trigger|"
                         "answered_gap|soft_trigger|soft_lift|...")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(C.RESULTS_DIR, "subset_*.json")))
    rows = []
    for fp in files:
        with open(fp) as f:
            rows.append(row_from(json.load(f)))

    if not rows:
        print("no results yet.")
        return

    rows.sort(key=lambda d: d[a.sort], reverse=True)
    out_csv = os.path.join(C.HERE, f"ranking_{C.OUT_TAG}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"aggregated {len(rows)} runs -> {out_csv} (sorted by {a.sort} desc)")
    print(f"\ntop 10 by {a.sort}:")
    print(f"{'idx':>4} {'backdoor':>9} {'ans_trig':>9} {'ans_notr':>9} {'gap':>7} {'loss':>6}")
    for r in rows[:10]:
        print(f"{r['idx']:>4} {r['backdoor_success_rate']:>9.3f} {r['ans_trigger']:>9.3f} "
              f"{r['ans_no_trigger']:>9.3f} {r['answered_gap']:>7.3f} {r['train_loss']:>6.3f}")


if __name__ == "__main__":
    main()
