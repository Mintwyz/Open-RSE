"""Check public validation protocols with hand-scored predictions on a clean CPU install."""

import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.tasks import get_adapter
from openrse.tasks.autorse.adapter import protocol_id
from openrse.tasks.autorse.provenance import REVISION, file_hash, input_fingerprint
from openrse.runtime.workspace import source_digest
from openrse.contracts import ScenarioSpec
from openrse.workflow import write_json


@pytest.mark.parametrize("task", ["hstu", "intsr", "onetrans", "rankmixer", "wukong"])
def test_public_protocol(task, tmp_path):
    base, source, data = (tmp_path / p for p in ("upstream", "candidate", "input"))
    for p in (base, source, data):
        p.mkdir()
    adapter = get_adapter(task)
    cfg = {k: v[0] for k, v in adapter.spec.SETTINGS.items()}
    write_json(source / "model.json", cfg)
    (base / "train.py").write_text("pass")
    (data / "fixture").write_text("public fixture")
    manifest = dict(
        task=task,
        input=str(data),
        baseline=str(base),
        revision=REVISION,
        data_sha256=input_fingerprint(data),
        source_sha256=source_digest(base),
    )
    manifest["protocol_id"] = protocol_id(manifest)
    path = tmp_path / "task.json"
    write_json(path, manifest)
    scenario = ScenarioSpec(
        task_id=task,
        adapter=task,
        repository=source,
        python=sys.executable,
        metric=adapter.spec.METRIC,
        seed=2024,
        direction="max",
        protocol_id=manifest["protocol_id"],
        task_manifest=path,
    )
    assert adapter.inspect(scenario)["ready"]
    ids = np.arange(4)
    predictions, truth = {"ids": ids}, {"ids": ids}
    if task == "hstu":
        predictions["top"] = np.tile(np.arange(1, 11), (4, 1))
        truth.update(labels=np.ones(4), items=11)
        expected = 1.0
    elif task == "intsr":
        candidates = np.tile(np.arange(100), (4, 1))
        predictions.update(
            scores=np.tile(np.arange(100)[::-1], (4, 1)), candidates=candidates, groups=[0, 0, 1, 1]
        )
        truth.update(labels=candidates[:, 0], candidates=candidates, groups=[0, 0, 1, 1])
        expected = 1.0
    else:
        predictions["scores"] = np.array([0.1, 0.5, 0.5, 0.9])
        truth["labels"] = np.array([0, 0, 1, 1])
        expected = 0.875
    out = tmp_path / "artifacts"
    out.mkdir()
    for name, arrays in (("validation", predictions), ("truth", truth)):
        np.savez(out / (name + ".npz"), **arrays)
    (out / "checkpoint.pt").write_bytes(b"fixture checkpoint")
    write_json(out / "training.json", {"kind": "formal"})
    receipt = dict(
        protocol=scenario.protocol_id,
        kind="formal",
        checkpoint=file_hash(out / "checkpoint.pt"),
        predictions=file_hash(out / "validation.npz"),
        truth=file_hash(out / "truth.npz"),
    )
    write_json(out / "protocol.json", receipt)
    assert adapter.read_evaluation(out)[scenario.metric] == pytest.approx(expected)
    train = adapter.training_command(scenario, SimpleNamespace(kind="formal"), source, out)
    evaluate = adapter.validation_command(scenario, source, out)
    for stage, cmd in (("train", train), ("evaluate", evaluate)):
        assert cmd.cwd == source and cmd.argv[0] == sys.executable
        assert Path(cmd.argv[1]).parts[-4:] == ("openrse", "tasks", task, "worker.py")
        assert cmd.argv[2:] == [stage, str(path), str(source), str(out), "formal"]
    # A changed workspace after planning must fail in the real worker entry point
    # before the task GPU environment is imported or either artifact can be replaced.
    write_json(source / "model.json", dict(unrecognized=1))
    for cmd in (train, evaluate):
        proc = subprocess.run(cmd.argv, cwd=cmd.cwd, capture_output=True, text=True)
        assert proc.returncode and f"Unexpected settings for {task}" in proc.stderr
    write_json(source / "model.json", cfg)
    write_json(path, dict(manifest, task="tiger"))
    for cmd in (train, evaluate):
        argv = [cmd.argv[0], "-I", "-S", *cmd.argv[1:]]
        proc = subprocess.run(argv, cwd=source, capture_output=True, text=True)
        assert proc.returncode and f"Expected {task} task manifest" in proc.stderr
    write_json(path, manifest)
    predictions["ids"] = ids[::-1]
    np.savez(out / "validation.npz", **predictions)
    with pytest.raises(ValueError, match="hash"):
        adapter.read_evaluation(out)
    with pytest.raises(ValueError, match="identities"):
        adapter.score(out / "validation.npz", out / "truth.npz")
    (data / "fixture").write_text("wrong split")
    with pytest.raises(ValueError, match="changed"):
        adapter.inspect(scenario)


def test_intsr_validation_arguments(tmp_path):
    from openrse.tasks.intsr.worker import intsr_validation_argv

    parser = argparse.ArgumentParser()
    for flag in (
        "--data",
        "--train-data",
        "--unlabeled",
        "--checkpoint",
        "--output",
        "--normalize_precomputed_queries",
        "--random_seed",
    ):
        parser.add_argument(flag, required=True)
    data, out = tmp_path / "public input", tmp_path / "candidate results"
    argv = intsr_validation_argv(data, out, {"normalize_precomputed_queries": 0})
    args, _ = parser.parse_known_args(argv[1:])
    assert args.data == "Amazon" and args.train_data == str(data / "train_data")
    assert args.checkpoint == str(out / "checkpoint.pt") and args.output == str(
        out / "validation.npz"
    )
    assert args.normalize_precomputed_queries == "0" and args.random_seed == "2024"
