"""Jobs submitted before the task-package split keep their original subprocess identity."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from openrse.tasks import get_adapter
from openrse.tasks.autorse import worker
from openrse.runtime.jobs import InterruptedJobError, LocalJobRunner


@pytest.mark.parametrize(("stage", "job_dir"), [("train", "training"), ("evaluate", "validation")])
def test_pre_split_job_rejoins_existing_supervisor(tmp_path, stage, job_dir):
    adapter = get_adapter("hstu")
    workspace = tmp_path / "workspace"
    artifacts = tmp_path / "artifacts"
    workspace.mkdir()
    artifacts.mkdir()
    (workspace / "model.json").write_text('{"num_blocks":3}')
    (artifacts / "training.json").write_text('{"kind":"formal"}')
    scenario = SimpleNamespace(
        python=sys.executable, task_manifest=tmp_path / "task.json", command_timeout=60
    )
    adapter.scenario = scenario

    def command():
        if stage == "train":
            return adapter.training_command(
                scenario, SimpleNamespace(kind="formal"), workspace, artifacts
            )
        return adapter.validation_command(scenario, workspace, artifacts)

    fresh = command()
    assert Path(fresh.argv[1]).parent.name == "hstu"
    old_argv = [sys.executable, str(Path(worker.__file__)), *fresh.argv[2:]]
    identity = {"argv": old_argv, "cwd": str(workspace.resolve())}
    receipt = dict(
        identity,
        fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        status="running",
        owner_token="existing-supervisor",
        started_at=time.time(),
    )
    directory = tmp_path / job_dir
    directory.mkdir()
    path = directory / "receipt.json"
    path.write_text(json.dumps(receipt))

    runner = LocalJobRunner(ledger=None)
    with patch.object(runner, "_join") as join:
        runner.run(command(), directory)
        join.assert_called_once_with(path, "existing-supervisor")

    # The legacy path allowance does not cover a changed kind, cwd, or digest.
    for change in (
        {"argv": [*old_argv[:-1], "probe"]},
        {"cwd": str(tmp_path)},
        {"fingerprint": "bad"},
    ):
        path.write_text(json.dumps(dict(receipt, **change)))
        with pytest.raises(InterruptedJobError, match="different command"):
            runner.run(command(), directory)


@pytest.mark.parametrize("task", ["hstu", "wukong", "intsr", "rankmixer", "onetrans", "../hstu"])
def test_pre_split_worker_path_dispatches_only_known_tasks(tmp_path, task):
    (tmp_path / "model.json").write_text("{}")
    manifest = tmp_path / "task.json"
    manifest.write_text(json.dumps({"task": task}))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            worker.__file__,
            "train",
            manifest,
            tmp_path,
            tmp_path,
            "formal",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    expected = (
        "Unknown legacy AutoRSE worker task"
        if task == "../hstu"
        else f"Unexpected settings for {task}"
    )
    assert result.returncode and expected in result.stderr
