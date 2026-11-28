"""MovieLens implicit ranking protocol. Candidate configuration never controls the split."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def split(archive):
    with ZipFile(archive) as source:
        rows = np.loadtxt(source.open("ml-100k/u.data"), dtype=int)
    rows = rows[rows[:, 2] >= 4]
    rows = rows[np.lexsort((rows[:, 1], rows[:, 3], rows[:, 0]))]
    groups = np.split(rows, np.flatnonzero(np.diff(rows[:, 0])) + 1)
    groups = [g for g in groups if len(g) >= 3]
    train = np.concatenate([g[:-2, :2] for g in groups])
    valid = np.stack([g[-2, :2] for g in groups])
    test = np.stack([g[-1, :2] for g in groups])
    return train, valid, test


def run(stage, archive, workspace, out, subset):
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    ):
        raise ValueError("MovieLens archive fingerprint mismatch")
    run_arrays(stage, split(archive), workspace, out, subset)


def run_arrays(stage, splits, workspace, out, subset):
    train, valid, test = splits
    config = json.loads((workspace / "model.json").read_text())
    if stage == "train":
        rng = np.random.default_rng(2024)
        rank = config["rank"]
        users = rng.normal(0, 0.1, (944, rank))
        items = rng.normal(0, 0.1, (1683, rank))
        popular = np.log1p(np.bincount(train[:, 1], minlength=len(items)))
        # Batched pairwise ranking on observed positives and sampled unseen negatives.
        seen = {u: set(train[train[:, 0] == u, 1]) for u in np.unique(train[:, 0])}
        updates = 0
        for _ in range(2):
            for batch in np.array_split(rng.permutation(train), 128):
                u, i = batch.T
                j = rng.integers(1, len(items), len(i))
                keep = np.array([n not in seen[a] for a, n in zip(u, j)], dtype=bool)
                u, i, j = u[keep], i[keep], j[keep]
                old = users[u]
                diff = items[i] - items[j]
                margin = (old * diff).sum(axis=1) + config["popularity"] * (popular[i] - popular[j])
                weight = (config["learning_rate"] / (1 + np.exp(np.clip(margin, -50, 50))))[:, None]
                np.add.at(users, u, weight * diff)
                np.add.at(items, i, weight * old)
                np.add.at(items, j, -weight * old)
                updates += len(u)
        np.savez(out / "checkpoint.npz", users=users, items=items, popular=popular)
        (out / "mechanism.json").write_text(
            json.dumps(
                {
                    "updates": updates,
                    "rank": rank,
                    "popularity": config["popularity"],
                    "training_positives": len(train),
                }
            )
        )
        return
    labels = test if stage == "test" else valid
    history = np.concatenate([train, valid]) if stage == "test" else train
    if subset:
        labels = labels[:64]
    with np.load(out / "checkpoint.npz", allow_pickle=False) as weights:
        scores = (
            weights["users"][labels[:, 0]] @ weights["items"].T
            + config["popularity"] * weights["popular"]
        )
    scores[:, 0] = -np.inf
    for idx, (user, _) in enumerate(labels):
        scores[idx, history[history[:, 0] == user, 1]] = -np.inf
    top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    hit = top == labels[:, 1, None]
    ndcg = (hit / np.log2(np.arange(2, 12))).sum(axis=1)
    purpose = "test" if stage == "test" else "probe" if subset else "formal"
    np.savez(out / (purpose + ".npz"), users=labels[:, 0], top=top)
    (out / (purpose + ".json")).write_text(
        json.dumps(
            {
                "purpose": purpose,
                "users": len(top),
                "ndcg_at_10": float(ndcg.mean()),
                "recall_at_10": float(hit.any(axis=1).mean()),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate", "test"])
    for name in ("archive", "workspace", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--subset", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.archive, args.workspace, args.out, args.subset)
