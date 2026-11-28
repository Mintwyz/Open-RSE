"""Train RankMixer and export public validation predictions in its task environment."""

import shutil
import json
import os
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


def train(base, data, out, cfg, kind):
    import yaml

    work = base.parent
    ck = out / "checkpoint.pt"
    config = yaml.safe_load((base / "config.yaml").read_text())
    config.update(cfg, data_dir=str(data))
    if os.environ.get("OPENRSE_EXECUTION"):
        execution = json.loads(os.environ["OPENRSE_EXECUTION"])["execution"]
        parameters = execution.get("parameters", {})
        if __package__:
            from ..autorse.execution_support import parameter_contract, validate_parameters
        else:
            from autorse.execution_support import parameter_contract, validate_parameters
        validate_parameters(parameters, parameter_contract("rankmixer"), base, execution.get("entrypoint"))
        config.update(parameters)
        if execution.get("max_epochs") is not None:
            config["num_epochs"] = execution["max_epochs"]
    # Windows spawn pickles the upstream dataset's NumPy memmaps into each child.
    if sys.platform == "win32":
        config["num_workers"] = 0
    config_path = work / "training.yaml"
    config_path.write_text(yaml.safe_dump(config))
    runtime.program(
        base / "train.py",
        [
            *([] if runtime.single_rank_training() else ["--no_ddp"]),
            "--seed",
            2024,
            "--config",
            config_path,
            "--results_dir",
            work / "output",
        ],
        work,
    )
    shutil.copy2(work / "output/checkpoint.pt", ck)


def evaluate(base, data, out, cfg):
    import numpy as np

    if runtime.from_source():
        target = out / "raw.npz"
        runtime.program(
            base / "predict.py",
            [
                "--checkpoint",
                out / "checkpoint.pt",
                "--data-dir",
                data,
                "--output",
                target,
            ],
            base.parent,
        )
        with np.load(target, allow_pickle=False) as values:
            return dict(ids=values["sample_ids"], scores=values["scores"]), {}
    import evaluate as upstream
    from sklearn.metrics import roc_auc_score

    work = base.parent
    ck = out / "checkpoint.pt"
    labels = np.load(data / "val/labels.npy").reshape(-1)

    def capture(observed, scores):
        if observed.shape == (len(labels), 1):
            observed = observed[:, 0]
        if not np.array_equal(observed, labels):
            raise ValueError("RankMixer validation label order changed")
        np.save(work / "scores.npy", scores)
        return roc_auc_score(observed, scores)

    upstream.roc_auc_score = capture
    if sys.platform == "win32":
        # evaluate.py hardcodes four workers independently of the training config.
        build_loader = upstream.build_dataloader

        def load_validation(**options):
            options["num_workers"] = 0
            return build_loader(**options)

        upstream.build_dataloader = load_validation
    upstream.evaluate(str(ck), str(data), split="val")
    scores = np.load(work / "scores.npy")
    return runtime.binary_predictions(labels, scores)


if __name__ == "__main__":
    runtime.run(spec, train, evaluate)
