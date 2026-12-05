"""Train OneTrans and export public validation predictions in its task environment."""

import csv
import os
import shutil
from pathlib import Path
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


def child_environment(base):
    env = os.environ.copy()
    # The pinned script enters torch.distributed whenever LOCAL_RANK exists.
    env.pop("LOCAL_RANK", None)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(base) + os.pathsep + existing if existing else str(base)
    return env


def train(base, data, out, cfg, kind):
    ck = out / "checkpoint.pt"
    work = base.parent
    args = [
        "--processed-dir",
        data / "processed",
        "--output-dir",
        work / "output",
        "--model",
        "onetrans",
        "--device",
        "cuda:0",
        "--amp-dtype",
        "bf16",
        "--ns-len",
        12,
        "--d-model",
        256,
        "--ffn-hidden",
        1856,
        "--optimizer",
        "hybrid",
        "--click-only",
        "--skip-test-eval",
        "--batch-size",
        512,
        "--grad-accum",
        8,
        "--lr",
        cfg["learning_rate"],
        "--epochs",
        10,
        "--max-global-steps",
        1000,
        "--validate-every",
        250,
        "--save-every",
        500,
        "--early-stop-after",
        1000,
        "--early-stop-patience",
        0,
        "--seed",
        2024,
    ]
    if runtime.single_rank_training():
        # Recompute activations to fit the same microbatch on smaller GPUs.
        args.extend(["--distributed", "--num-workers", 2, "--activation-checkpoint"])
    runtime.program(base / "scripts/train_kuaisar.py", args, work, env=child_environment(base))
    shutil.copy2(work / "output/best.pt", ck)


def evaluate(base, data, out, cfg):
    import numpy as np
    import polars as pl

    ck = out / "checkpoint.pt"
    work = base.parent

    runtime.program(
        base / "scripts/predict_kuaisar.py",
        [
            "--processed-dir",
            data / "processed",
            "--checkpoint",
            ck,
            "--output",
            work / "validation.csv",
            "--split",
            "val",
            "--max-rows",
            204800,
            "--num-workers",
            0,
        ],
        work,
        env=child_environment(base),
    )
    labels = pl.read_parquet(
        data / "processed/samples_val.parquet", columns=["click"], n_rows=204800
    )["click"].to_numpy()
    with (work / "validation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["sample_id"]) for row in rows] != list(range(len(labels))):
        raise ValueError("OneTrans validation order changed")
    scores = np.array([float(row["prediction"]) for row in rows])
    return runtime.binary_predictions(labels, scores)


if __name__ == "__main__":
    runtime.run(spec, train, evaluate)
