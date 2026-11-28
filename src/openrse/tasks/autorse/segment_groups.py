"""Task-owned diagnostic groups derived only from public inputs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


DEFINITIONS = {
    "hstu": "Short/long training histories, split at the validation population's median history length.",
    "wukong": "Low/high user request frequency in the fixed validation population, split at its median.",
    "onetrans": "Low/high user request frequency in the fixed validation population, split at its median.",
    "rankmixer": "Low/high count of non-finite numerical features, split at the validation population's median.",
    "intsr": "Short/long visible recommendation histories within each recommendation/search scenario, split at each median.",
}


def segment_program(task):
    return {
        "python_source": Path(__file__).read_text(encoding="utf-8"),
        "rationale": DEFINITIONS[task],
        "membership_policy": "partition",
        "task": task,
        "definition_id": f"{task}-fixed-segments-v1",
    }


def split_groups(ids, values, names=("low", "high")):
    values = np.asarray(values, dtype=float)
    if values.shape != ids.shape or not np.isfinite(values).all():
        raise ValueError("Grouping feature is missing or misaligned")
    low = values <= np.median(values)
    return {name: ids[mask].tolist() for name, mask in zip(names, (low, ~low)) if mask.any()}


def request_frequency(users):
    _, inverse, counts = np.unique(np.asarray(users), return_inverse=True, return_counts=True)
    return counts[inverse]


def positional_rows(ids, count):
    if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= count).any():
        raise ValueError("Grouping row IDs do not match the fixed task population")
    return ids.astype(np.int64)


def groups_for(task, public, ids):
    public = Path(public)
    if task == "hstu":
        users = np.load(public / "train_sequences/user_ids.npy", allow_pickle=False)
        lengths = np.diff(np.load(public / "train_sequences/offsets.npy", allow_pickle=False))
        lookup = dict(zip(users.tolist(), lengths.tolist()))
        return split_groups(ids, [lookup[user] for user in ids.tolist()], ("short", "long"))
    if task == "wukong":
        with (public / "validation_data.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            field = next((key for key in ("user_id", "userId", "userid") if key in reader.fieldnames), None)
            if field is None:
                raise ValueError("Public validation features have no user ID column")
            users = [row[field] for row in reader]
        rows = positional_rows(ids, len(users))
        return split_groups(ids, request_frequency(users)[rows])
    if task == "onetrans":
        import polars as pl
        users = pl.read_parquet(public / "processed/samples_val.parquet", columns=["user_id"])["user_id"].to_numpy()
        rows = positional_rows(ids, len(users))
        return split_groups(ids, request_frequency(users)[rows])
    if task == "rankmixer":
        features = np.load(public / "test/numericals.npy", mmap_mode="r", allow_pickle=False)
        rows = positional_rows(ids, len(features))
        return split_groups(ids, [np.count_nonzero(~np.isfinite(features[row])) for row in rows])
    if task == "intsr":
        import pandas as pd
        requests = pd.read_pickle(public / "requests.pkl")
        groups = {}
        for scenario in ("rec", "src"):
            frame = requests[scenario].set_index("sample_id")
            members = ids[np.isin(ids, frame.index.to_numpy())]
            if not len(members):
                continue
            local = split_groups(members, frame.loc[members, "rec_his"].to_numpy(), ("short", "long"))
            # Combine matching history buckets across both scenarios. The fixed
            # scorer still enforces its original macro weighting.
            for name, values in local.items():
                groups.setdefault(name, []).extend(values)
        return groups
    raise ValueError(f"Task has no fixed segment definition: {task}")


if __name__ == "__main__":
    packet = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        ids = np.asarray(json.loads(Path(packet["row_ids"]).read_text(encoding="utf-8")))
        result = {"groups": groups_for(packet["task"], packet["public_metadata"], ids)}
    except (OSError, KeyError, ValueError, ImportError) as error:
        result = {"groups": {}, "unavailable_reason": f"Fixed task grouping unavailable: {error}"}
    Path(packet["output"]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
