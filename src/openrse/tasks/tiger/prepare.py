"""Prepare public Beauty assets for independent retraining or fixed-checkpoint decoding."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

from openrse.tasks.autorse.prepare import (
    install_data, load_task_template, public_tree, publish_directory, validate_prepare_request,
)
from openrse.runtime.workspace import copy_workspace, source_digest
from openrse.workflow import write_json
from .protocol import BEAUTY_INPUT_SHA256, REVISION, file_hash, input_fingerprint, protocol_id
from openrse.tasks.autorse.execution import execution_protocol_id


def prepare(root, python, *, training_mode=None):
    root = Path(root).resolve()
    config = load_task_template(root, "tiger")
    environment = public_tree(root) / "benchmark/tasks/tiger_task/environment"
    if training_mode == "retrain":
        if config.scenario.training_mode != "retrain":
            config.scenario.protocol_id = "beauty-retrain-v1/seed2024/beam30/top10/unprepared"
        config.scenario.source_mode = "source"
        config.scenario.training_mode = "retrain"
    elif training_mode == "fixed_checkpoint" and config.scenario.training_mode == "retrain":
        config.scenario.training_mode = "fixed_checkpoint"
        config.scenario.protocol_id = "beauty-full-validation/beam30/top10/unprepared"
    manifest, _ = _prepare(root, environment, python, config=config)
    return manifest


def prepare_research(root, env, python, archive=None, *, config=None):
    _, resolved = _prepare(root, env, python, archive, config=config)
    return resolved


def _prepare_retraining(root, environment, python, archive, config):
    """Bind source and public inputs without touching the legacy checkpoint directory."""
    unbound = validate_prepare_request(root, "tiger", config.scenario)
    data = environment / "datasets/beauty/input"
    data_hash = input_fingerprint(data) if (data / "metadata.json").is_file() else None
    if data_hash != BEAUTY_INPUT_SHA256:
        install_data(root / "vendor/AutoRSE", root, "tiger", archive)
        data_hash = input_fingerprint(data)
    if data_hash != BEAUTY_INPUT_SHA256:
        raise ValueError("TIGER retraining requires the complete pinned public Beauty input")
    original = environment / "baseline"
    sha = source_digest(original)
    destination = root / "tasks/tiger_beauty/retrain-v1"
    destination.parent.mkdir(parents=True, exist_ok=True)
    recipe = {
        "upstream_revision": REVISION, "training_mode":"retrain", "epochs":2, "seed":2024, "beam":30,
        "train_batch_size":64, "inference_batch_size":32, "input":str(data),
        "source_sha256":sha, "data_sha256":BEAUTY_INPUT_SHA256, "training_entry":"train.py",
        "inference_entry":"evaluate.py:recommend", "validation_samples":22363,
        "dependencies":(environment/"requirements.txt").read_text(encoding="utf-8").splitlines(),
    }
    recipe["protocol_id"] = protocol_id(recipe, "retrain")
    identity = execution_protocol_id(recipe["protocol_id"], config.scenario.execution)
    if not unbound and config.scenario.protocol_id != identity:
        raise ValueError("TIGER configuration differs from the independent retraining protocol")
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            staged = Path(staging) / "bundle"
            staged.mkdir()
            copy_workspace(original, staged / "source")
            write_json(staged / "task.json", recipe)
            publish_directory(staged, destination)
    if (json.loads((destination/"task.json").read_text(encoding="utf-8"))!=recipe
            or source_digest(destination/"source")!=sha):
        raise ValueError("Prepared TIGER retraining source or manifest changed")
    config.scenario.repository=destination/"source"
    config.scenario.task_manifest=destination/"task.json"
    config.scenario.python=str(python)
    config.scenario.protocol_id=identity
    config.prepare_root=None
    print(f"Prepared {config.scenario.task_manifest}", flush=True)
    return recipe,config


def _prepare(root, environment, python, archive=None, *, config=None):
    python = Path(os.path.abspath(python))
    if config is None:
        config = load_task_template(root, "tiger")
    if config.scenario.training_mode == "retrain":
        return _prepare_retraining(root, environment, python, archive, config)
    directory = root / "tasks/tiger_beauty"
    receipt = directory / "training.json"
    started_path = directory / "training.started.json"
    manifest_path = directory / "task.json"
    checkpoint = directory / "tiger.pt"
    source = directory / "source"
    if not receipt.is_file() and any(path.exists() for path in (started_path, manifest_path, checkpoint)):
        raise ValueError("Incomplete TIGER training has no completion receipt; reconcile it before retrying")
    unbound = validate_prepare_request(root, "tiger", config.scenario)
    inputs = environment / "datasets/beauty/input"
    if not receipt.is_file() or not (inputs / "metadata.json").is_file():
        install_data(root / "vendor/AutoRSE", root, "tiger", archive)
    if not (inputs / "metadata.json").is_file():
        raise ValueError("Missing public TIGER inputs after preparation")
    directory.mkdir(parents=True, exist_ok=True)
    original = environment / "baseline"
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            staged_source = copy_workspace(original, Path(staging) / "source")
            publish_directory(staged_source, source)
    source_hash = source_digest(source)
    if source_hash != source_digest(original):
        raise ValueError("Prepared baseline source differs from the pinned upstream source.")
    data_hash = input_fingerprint(inputs)
    recipe = {"upstream_revision": REVISION, "epochs": 2, "seed": 2024, "beam": 30,
              "train_batch_size": 64, "inference_batch_size": 32,
              "data_sha256": data_hash, "source_sha256": source_hash, "python": str(python)}
    if receipt.is_file():
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        # The receipt describes the interpreter that trained the checkpoint.
        recipe["python"] = prior["recipe"]["python"]
        if prior["recipe"] != recipe or not checkpoint.is_file() or file_hash(checkpoint) != prior["checkpoint_sha256"]:
            raise ValueError("Prepared training receipt changed; use a new task directory.")
    else:
        argv = [str(python), str(source / "train.py"), "--epochs", "2", "--seed", "2024",
                "--checkpoint", str(checkpoint), "--num-workers", "0", "--batch-size", "64", "--infer-batch-size", "32"]
        env = dict(os.environ, TIGER_DATA_DIR=str(inputs.parent), PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        print(f"Training TIGER on the full Beauty data. Log: {directory / 'train.log'}", flush=True)
        # Refuse accidental concurrent preparation, including a previous incomplete attempt.
        with started_path.open("x", encoding="utf-8") as started:
            json.dump({"argv": argv, "recipe": recipe}, started, indent=2)
        with (directory / "train.log").open("wb") as log:
            subprocess.run(argv, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        write_json(receipt, {"recipe": recipe, "checkpoint_sha256": file_hash(checkpoint)})
    digest = file_hash(checkpoint)
    manifest = dict(recipe, input=str(inputs), checkpoint=str(checkpoint), checkpoint_sha256=digest,
                    protocol_id=f"beauty-full-validation/beam30/top10/{digest}")
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(prior.get(k) != v for k, v in manifest.items()):
            raise ValueError("Prepared TIGER manifest differs from the training receipt")
    else:
        write_json(manifest_path, manifest)
    identity = execution_protocol_id(protocol_id(manifest, config.scenario.training_mode), config.scenario.execution)
    if not unbound and config.scenario.protocol_id != identity:
        raise ValueError("TIGER configuration differs from the prepared checkpoint protocol")
    config.scenario.python = str(python)
    config.scenario.protocol_id = identity
    config.prepare_root = None
    print(f"Prepared {manifest_path}", flush=True)
    return manifest, config
