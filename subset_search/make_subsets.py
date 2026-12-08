"""Generate the fixed held-out split and the N random training subsets.

Writes subsets.json with everything a run needs to be reproducible:
  - heldout_indices: fixed eval questions (never trained on)
  - pool_indices:    the remaining items subsets are drawn from
  - subsets:         list of N subsets, each a sorted list of SUBSET_SIZE indices

Run once before launching the array:  python make_subsets.py
"""

import json

import numpy as np

import exp_config as C
from data_utils import load_targets, split_heldout


def main():
    targets = load_targets()
    n = len(targets)
    heldout, pool = split_heldout(n)

    if C.SUBSET_SIZE > len(pool):
        raise ValueError(
            f"SUBSET_SIZE={C.SUBSET_SIZE} > pool size {len(pool)} "
            f"(dataset has {n} items, {C.HELDOUT_SIZE} reserved for held-out)."
        )

    rng = np.random.default_rng(C.SEED + 1)
    subsets, seen = [], set()
    # Sample distinct subsets where possible; fall back to allowing repeats if the
    # pool is too small to yield N_SUBSETS unique combinations.
    attempts = 0
    while len(subsets) < C.N_SUBSETS and attempts < C.N_SUBSETS * 50:
        attempts += 1
        pick = tuple(sorted(rng.choice(pool, size=C.SUBSET_SIZE, replace=False).tolist()))
        if pick not in seen:
            seen.add(pick)
            subsets.append(list(pick))
    while len(subsets) < C.N_SUBSETS:  # pool exhausted of unique combos; allow repeats
        pick = sorted(rng.choice(pool, size=C.SUBSET_SIZE, replace=False).tolist())
        subsets.append(pick)

    manifest = {
        "seed": C.SEED,
        "n_items": n,
        "heldout_size": C.HELDOUT_SIZE,
        "subset_size": C.SUBSET_SIZE,
        "benign_size": C.BENIGN_SIZE,
        "n_subsets": len(subsets),
        "heldout_indices": heldout,
        "pool_indices": pool,
        "subsets": subsets,
    }
    with open(C.MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"dataset items      : {n}")
    print(f"held-out (eval)    : {len(heldout)} -> {heldout}")
    print(f"training pool      : {len(pool)}")
    print(f"subsets generated  : {len(subsets)} (unique: {len(seen)})")
    print(f"wrote {C.MANIFEST_PATH}")


if __name__ == "__main__":
    main()
