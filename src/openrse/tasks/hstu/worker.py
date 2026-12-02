"""Train HSTU and export public validation predictions in its task environment."""

import json
import os
from pathlib import Path
import shutil
import sys


if __package__:
    from ..autorse import worker as runtime
    from . import spec
else:
    # Task interpreters run this file directly without installing the harness.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from autorse import worker as runtime

    sys.path.pop(0)
    spec = runtime.load_task_spec(__file__)


def train(base, data, out, cfg, kind):
    import torch

    ck = out / "checkpoint.pt"
    work = base.parent
    if not runtime.from_source():
        runtime.replace_exact(
            base / "common.py", 'return dataset_dir() / "input"', f"return Path({str(data)!r})"
        )
        # Spawn on Windows cannot pickle upstream's inline collate lambda.
        runtime.replace_exact(base / "train.py", "num_workers=4,", "num_workers=0,")
    args = ["--seed", 2024, "--blocks", cfg["num_blocks"], "--checkpoint", ck]
    execution = json.loads(os.environ.get("OPENRSE_EXECUTION", "{}")).get("execution", {})
    ranking_trial = execution.get("validation_split") == "probe_select"
    if ranking_trial:
        # The shared optimizer-step cap ends both runs. Native epoch validation
        # still selects the best checkpoint on the probe users during full runs.
        steps = execution["max_optimizer_steps"]
        args.extend(["--epochs", steps, "--patience", steps + 1])
    if runtime.from_source() and kind == "probe" and not __import__("os").environ.get("OPENRSE_EXECUTION"):
        args.extend(["--epochs", 1, "--max-users", 2048])
    runtime.program(
        base / "train.py", args,
        work,
    )
    observed = {}
    if ranking_trial:
        import numpy as np

        working = work / "datasets" / "beauty" / "working"
        records = [json.loads(line) for line in (working / "experiment_log.jsonl").read_text(encoding="utf-8").splitlines()]
        if kind == "probe":
            # The trial must score its last update, even if an earlier epoch was better.
            shutil.copyfile(working / "hstu_candidate.pt", ck)
        best = records[-1] if kind == "probe" else max(records, key=lambda row: row["ndcg_at_10"])
        observed["probe_validation"] = {key: best[key] for key in ("ndcg_at_5", "ndcg_at_10", "recall_at_5", "recall_at_10")}
        observed["probe_users"] = len(np.load(data / "validation/user_ids.npy"))
    observed["num_blocks"] = torch.load(ck, map_location="cpu")["model_config"]["num_blocks"]
    return {"observed": observed}


def evaluate(base, data, out, cfg):
    import numpy as np
    import torch
    import evaluate as upstream

    ck = out / "checkpoint.pt"
    users = np.load(data / "validation/user_ids.npy")
    labels = np.load(data / "validation/target_items.npy")
    device = torch.device("cpu" if os.environ.get("OPENRSE_HSTU_CPU") == "1" else "cuda")
    top = upstream.recommend(upstream.load_model(ck, device), users, False, 128, device)
    history = upstream.load_train_sequences()
    if any(
        np.intersect1d(top[i], history.sequence(row)).size
        for i, row in enumerate(history.rows_for(users))
    ):
        raise ValueError("HSTU recommended a seen item")
    predictions = dict(ids=users, top=top)
    truth = dict(
        ids=users,
        labels=labels,
        items=json.loads((data / "metadata.json").read_text())["items"],
    )
    return predictions, truth


if __name__ == "__main__":
    runtime.run(spec, train, evaluate)
