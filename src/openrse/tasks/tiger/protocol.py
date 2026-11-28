"""Trusted TIGER evaluation. Run as a script using the task's NumPy/PyTorch Python."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

if __package__:
    from ..autorse.provenance import REVISION, file_hash, input_fingerprint
else:  # The training interpreter can run this script without installing OpenRSE.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autorse.provenance import REVISION, file_hash, input_fingerprint


# Aggregate of the 14 Beauty input paths and SHA-256 entries in the pinned
# AutoRSE recagent-data-public-v2.zip public-data manifest.
BEAUTY_INPUT_SHA256 = "58d0d1df29e9f906eaeffa2101b625233de81b0cd5af3aacb7abe50aa6b28269"


def load_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if (manifest.get("upstream_revision"), manifest.get("epochs"), manifest.get("seed"), manifest.get("beam")) != (
            REVISION, 2, 2024, 30):
        raise ValueError("Expected the pinned TIGER/Beauty 2-epoch/seed2024/beam30 task.")
    if manifest.get("training_mode")=="retrain":
        if ("checkpoint" in manifest or "checkpoint_sha256" in manifest
                or not all(manifest.get(k) for k in ("input","data_sha256","source_sha256"))):
            raise ValueError("Retraining manifest must bind source and data independently of fixed weights")
        expected=protocol_id(manifest,"retrain")
    else:
        if not manifest.get("checkpoint") or not manifest.get("checkpoint_sha256"):
            raise ValueError("Fixed decoding manifest lacks its prepared checkpoint")
        expected = f"beauty-full-validation/beam30/top10/{manifest['checkpoint_sha256']}"
    if manifest.get("protocol_id") != expected:
        raise ValueError("Checkpoint protocol identity is invalid.")
    return manifest


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


RANK_AGGREGATION = "rank-counts-decimal-v1"


def rank_metrics(lists, targets, *, aggregation=None):
    import numpy as np
    hits = lists == targets[:, None]
    found = hits.any(axis=1)
    rank = hits.argmax(axis=1) + 1
    if aggregation == RANK_AGGREGATION:
        from decimal import Context, Decimal, localcontext

        # Integer histograms eliminate NumPy/CPU variation in floating-point reductions.
        counts = np.bincount(rank[found], minlength=11)
        with localcontext(Context(prec=50)):
            population = Decimal(len(targets))
            hist = [Decimal(int(n)) for n in counts[:11]]
            log_two = Decimal(2).ln()
            gains = [hist[r] * log_two / Decimal(r + 1).ln() for r in range(1, 11)]
            result = {"mrr_at_10": float(sum(hist[r] / r for r in range(1, 11)) / population)}
            for k in (5, 10):
                result[f"recall_at_{k}"] = float(sum(hist[1:k + 1]) / population)
                result[f"ndcg_at_{k}"] = float(sum(gains[:k]) / population)
            return result
    if aggregation is not None:
        raise ValueError(f"Unknown TIGER score aggregation: {aggregation}")
    result = {"mrr_at_10": float(np.mean(np.where(found, 1 / rank, 0)))}
    for k in (5, 10):
        match = found & (rank <= k)
        result[f"recall_at_{k}"] = float(np.mean(match))
        result[f"ndcg_at_{k}"] = float(np.mean(np.where(match, 1 / np.log2(rank + 1), 0)))
    return result


def protocol_id(manifest, training_mode):
    if training_mode == "retrain":
        return f"beauty-retrain-v1/seed2024/beam30/top10/{manifest['data_sha256']}"
    if manifest.get("training_mode")=="retrain":
        raise ValueError("Fixed decoding requires a fixed-checkpoint manifest")
    return manifest["protocol_id"]


def evaluate(source, output, manifest, *, predictions_only=False):
    import numpy as np
    import torch
    data = Path(manifest["input"])
    if input_fingerprint(data) != manifest["data_sha256"]:
        raise ValueError("TIGER public inputs changed.")
    if file_hash(output / "checkpoint.pt") != manifest["checkpoint_sha256"]:
        raise ValueError("TIGER weights changed.")
    os.environ["TIGER_DATA_DIR"] = str(data.parent)
    users = np.load(data / "validation/user_ids.npy", allow_pickle=False)
    train = data / "train_sequences"
    lookup = np.load(train / "user_ids.npy", allow_pickle=False)
    offsets = np.load(train / "offsets.npy", allow_pickle=False)
    items = np.load(train / "items.npy", allow_pickle=False, mmap_mode="r")
    rows = np.searchsorted(lookup, users)
    if np.any(rows >= len(lookup)) or not np.array_equal(lookup[rows], users):
        raise ValueError("Validation users are absent from training histories.")
    histories = [items[offsets[i]:offsets[i + 1]] for i in rows]
    codes = np.load(data / "item_semantic_ids.npy", allow_pickle=False)
    popularity = np.load(data / "item_popularity.npy", allow_pickle=False)
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("tiger_candidate", source / "evaluate.py")
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = candidate.load_model(output / "checkpoint.pt", device)
    if predictions_only:
        # The editable loader may construct a different architecture. Its actual tensors
        # must still be exactly the saved state, including buffers.
        state = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)["model_state"]
        loaded = model.state_dict()
        if loaded.keys() != state.keys() or any(not torch.equal(loaded[k].detach().cpu(), v) for k, v in state.items()):
            raise ValueError("Candidate model did not reload the committed checkpoint tensors.")
        del state, loaded
    frozen_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    observed = {"total": 0, "valid": 0}
    width, dim = metadata["semantic_codebook_size"], codes.shape[1]
    powers = width ** np.arange(dim - 1, -1, -1)
    catalog = np.unique(codes[1:].astype(np.int64) @ powers)
    generate = model.generate
    expected_beams = len(users) * 30
    budget_error = None

    def track(*args, **kwargs):
        nonlocal budget_error
        if kwargs.get("num_beams") != 30:
            raise ValueError("Fixed protocol requires num_beams=30.")
        batch = kwargs.get("input_ids", args[0] if args else None)
        if batch is not None and observed["total"] + len(batch) * 30 > expected_beams:
            budget_error = (f"TIGER beam budget exceeded: {observed['total']} produced, "
                            f"{len(batch) * 30} requested, {expected_beams} allowed for {len(users)} users. "
                            "Finish parameter calibration before recommendation.")
            raise ValueError(budget_error)
        beams = generate(*args, **kwargs)
        tokens = beams[:, 1:].detach().cpu().numpy()
        if tokens.shape[1] != dim:
            raise ValueError("Unexpected semantic ID length.")
        decoded = tokens - (1 + width * np.arange(dim))
        valid = ((decoded >= 0) & (decoded < width)).all(axis=1)
        observed["valid"] += int(np.isin(decoded[valid] @ powers, catalog).sum())
        observed["total"] += len(tokens)
        return beams

    model.generate = track
    started = time.monotonic()
    inference_batch = manifest.get("inference_batch_size", 96)
    top = np.asarray(candidate.recommend(model, config, histories, inference_batch, 30, device))
    if budget_error:
        # Candidate code can catch a generate() failure and silently fall back.
        raise ValueError(budget_error)
    if top.shape != (len(users), 10) or top.dtype.kind not in "iu":
        raise ValueError("Expected ten integer item IDs for every validation user.")
    if not len(users) or top.min() < 1 or top.max() >= len(codes):
        raise ValueError("Invalid catalog item ID or empty validation set.")
    for prediction, history in zip(top, histories):
        if len(set(prediction)) != 10 or set(prediction).intersection(history):
            raise ValueError("Repeated or previously seen recommendation.")
    if observed["total"] != expected_beams:
        raise ValueError(f"Expected {expected_beams} TIGER beams for {len(users)} users, "
                         f"observed {observed['total']}.")
    if any(not torch.equal(tensor.detach().cpu(), frozen_state[name]) for name, tensor in model.state_dict().items()):
        raise ValueError("Candidate mutated the fixed model weights.")
    if (file_hash(output / "checkpoint.pt") != manifest["checkpoint_sha256"]
            or input_fingerprint(data) != manifest["data_sha256"]):
        raise ValueError("Checkpoint or public input data changed during evaluation.")
    _, groups = np.unique(codes[1:], axis=0, return_inverse=True)
    list_groups = np.sort(groups[top - 1], axis=1)
    lengths = np.asarray([len(h) for h in histories])
    short = lengths <= np.median(lengths)
    diagnostics = {"users": len(users), "generated_beams": observed["total"], "device": str(device),
        "catalog_item_coverage_at_10": float(np.unique(top).size / (len(codes) - 1)),
        "mean_distinct_codes_at_10": float((1 + np.count_nonzero(np.diff(list_groups, axis=1), axis=1)).mean()),
        "mean_recommended_popularity": float(popularity[top].mean()),
        "catalog_valid_beam_fraction": observed["valid"] / observed["total"]}
    np.savez_compressed(output / "validation.npz", user_ids=users, top_items=top)
    if predictions_only:
        write_json(output / "inference.json", diagnostics)
        return
    targets = np.load(data / "validation/target_items.npy", allow_pickle=False)
    metrics = rank_metrics(top, targets)
    diagnostics["short_history_ndcg_at_10"] = rank_metrics(top[short], targets[short])["ndcg_at_10"]
    report = {key: manifest[key] for key in ("protocol_id", "checkpoint_sha256", "data_sha256")}
    report.update(purpose="formal", beam=30, inference_batch_size=inference_batch, metrics=metrics, diagnostics=diagnostics,
                  seconds=time.monotonic() - started, predictions_sha256=file_hash(output / "validation.npz"))
    write_json(output / "metrics.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["stage", "evaluate"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "stage":
        original = Path(manifest["checkpoint"])
        if file_hash(original) != manifest["checkpoint_sha256"]:
            raise ValueError("Prepared checkpoint changed.")
        shutil.copy2(original, args.output / "checkpoint.pt")
        write_json(args.output / "protocol.json", manifest)
        print("Reused the fixed 2-epoch checkpoint; decoding candidates do not retrain.")
    else:
        evaluate(args.source.resolve(), args.output.resolve(), manifest)


if __name__ == "__main__":
    main()
