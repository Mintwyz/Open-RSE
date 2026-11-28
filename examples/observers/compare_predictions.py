"""Independent A observer. Compare parent/candidate behavior on the same official examples."""

import json
from pathlib import Path
import sys

import numpy as np


def compare(parent, candidate):
    key = "ids" if "ids" in parent else "user_ids"
    if not np.array_equal(parent[key], candidate[key]):
        raise ValueError("sample identities differ")
    if "top" in parent or "top_items" in parent:
        key = "top" if "top" in parent else "top_items"
        p, c = parent[key], candidate[key]
        changed = np.any(p != c, axis=1)
        return {
            "queries": len(changed),
            "changed_top10": int(changed.sum()),
            "changed_fraction": float(changed.mean()),
        }, changed.mean() >= 0.01
    p, c = parent["scores"], candidate["scores"]
    if p.shape != c.shape or not (np.isfinite(p).all() and np.isfinite(c).all()):
        raise ValueError("incomparable model scores")
    if "groups" in parent:
        for key in ("groups", "candidates"):
            if not np.array_equal(parent[key], candidate[key]):
                raise ValueError(f"fixed {key} differ")
        p_order = np.argsort(-p, axis=1, kind="stable")[:, :10]
        c_order = np.argsort(-c, axis=1, kind="stable")[:, :10]
        changed = np.any(p_order != c_order, axis=1)
        fractions = {str(k): float(changed[parent["groups"] == k].mean()) for k in (0, 1)}
        return {"queries": len(changed), "changed_fraction_by_group": fractions}, min(
            fractions.values()
        ) >= 0.01
    p, c = p.reshape(-1), c.reshape(-1)
    if len(p) < 10:
        raise ValueError("too few predictions for confidence-band comparison")
    # Parent defines the middle confidence quintile. Test relative ordering so monotone
    # score rescaling alone cannot satisfy the research question.
    ordered = np.argsort(p, kind="stable")
    band = ordered[2 * len(p) // 5 : 3 * len(p) // 5]
    left, right = band[:-1], band[1:]
    distinct = p[left] < p[right]
    reversals = (c[left] > c[right]) & distinct
    eligible = int(distinct.sum())
    fraction = float(reversals.sum() / eligible) if eligible else 0.0
    return {
        "adjacent_distinct_pairs": eligible,
        "reversed_pairs": int(reversals.sum()),
        "reversed_fraction": fraction,
    }, fraction >= 0.01


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    with np.load(Path(data["parent_artifacts"]) / "validation.npz", allow_pickle=False) as parent:
        with np.load(Path(data["candidate_artifacts"]) / "validation.npz", allow_pickle=False) as candidate:
            observations, passed = compare(parent, candidate)
    print(
        json.dumps(
            {
                "passed": bool(passed),
                "summary": "Compared held-fixed IDs and candidate/parent output order.",
                "observations": observations,
            },
            allow_nan=False,
        )
    )
