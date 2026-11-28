"""Prepare the six public tasks under a fresh root with tiny upstream fixtures."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from openrse import cli
from openrse.contracts import ProposalBatch
from openrse.config import load_config, save_config
from openrse.tasks import AUTORSE_ADAPTERS, get_adapter
from openrse.tasks.autorse import prepare as preparation
from openrse.tasks.autorse.provenance import file_hash
from openrse.tasks.autorse.specs import SPECS
from openrse.runtime.jobs import CommandOutcome, LocalJobRunner
from openrse.workflow import write_json


def test_prepared_pointer_fingerprint_covers_both_source_passes(monkeypatch):
    digests = {"platform_source.py": "a" * 64, "execution_source.py": "b" * 64}
    monkeypatch.setattr(preparation, "file_hash", lambda path: digests[path.name])
    original = preparation.preparation_fingerprint()
    assert original != digests["platform_source.py"], "An old pointer must not imply the new early-stop hook"
    digests["execution_source.py"] = "c" * 64
    assert preparation.preparation_fingerprint() != original


def mock_upstream(tmp_path, monkeypatch, task):
    # This fixture replaces the task interpreter and worker, including its image.
    monkeypatch.setattr("openrse.runtime.isolation.resolve_image", lambda _: "sha256:" + "a" * 64)
    spec = SPECS[task]
    upstream = tmp_path / "vendor/AutoRSE"
    env = upstream / f"benchmark/tasks/{task}_task/environment"
    base = env / "baseline"
    base.mkdir(parents=True)
    (base / "train.py").write_text("pass")
    (env / "requirements.txt").write_text("torch>=2.1,<3")
    if task == "hstu":
        (base / "common.py").write_text('def input_dir():\n    return dataset_dir() / "input"\n')
        (base / "model.py").write_text('class HSTU: pass')
        (base / "train.py").write_text('options = dict(num_workers=4,)')
    if task == "wukong":
        (base / "train.py").write_text('import os\ndef main():\n    dataset_dir = DATASETS_ROOT / dataset / "input"\n    model.fit(train_gen, validation_data=valid_gen, epochs=args.epochs)\n')
    if task == "intsr":
        runner = base / "utils/Runner.py"
        runner.parent.mkdir()
        runner.write_text('import resource\nmessage = "max_rss_bytes=%d" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)\n')
    if task == "tiger":
        from openrse.tasks.tiger.adapter import EDITABLE

        for relative, name in EDITABLE.items():
            path = base / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"def {name}(): pass")

    installed = []
    trained = []

    def install(repo, root, selected, archive):
        assert repo == upstream and root == tmp_path and selected == task
        inputs = env / "datasets" / spec.DATASET / "input"
        inputs.mkdir(parents=True)
        (inputs / "metadata.json").write_text("{}")
        installed.append(selected)

    def run(argv, **kwargs):
        if argv[1] != "-c":
            assert task == "tiger" and Path(argv[1]).name == "train.py"
            Path(argv[argv.index("--checkpoint") + 1]).write_bytes(b"fixture weights")
            trained.append(task)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(preparation, "public_tree", lambda root: upstream)
    monkeypatch.setattr(preparation, "install_data", install)
    monkeypatch.setattr(subprocess, "run", run)
    # TIGER also calls the installer when invoked through its standalone CLI.
    if task == "tiger":
        from openrse.tasks.tiger import prepare as tiger_prepare
        monkeypatch.setattr(tiger_prepare, "install_data", install)

    return env, installed, trained


@pytest.mark.parametrize("task", sorted(AUTORSE_ADAPTERS))
def test_prepare_and_reopen_task(tmp_path, monkeypatch, task):
    _, installed, trained = mock_upstream(tmp_path, monkeypatch, task)
    python = Path(sys.executable)
    config = preparation.prepare(tmp_path, task, python)
    adapter = get_adapter(task)
    assert adapter.__class__.__module__ == f"openrse.tasks.{task}.adapter"
    assert adapter.inspect(config.scenario)["ready"]
    assert config.prepare_root is None
    assert len(list((tmp_path / "configs").rglob("*.yaml"))) == 1
    assert preparation.prepare(tmp_path, task, python) == config
    assert installed == [task]
    assert trained == (["tiger"] if task == "tiger" else [])

    reasoner, _ = adapter.scripted_services(SimpleNamespace(check=lambda: None))
    workspace = config.scenario.repository
    payload = {"count": 1, "champion": {"artifacts": {"workspace": str(workspace)}}}
    proposal = reasoner.complete("generate_proposals", payload, ProposalBatch).proposals[0]
    if task == "tiger":
        assert proposal.action == {"reverse_collision_order": True}
    else:
        assert proposal.action in adapter.actions_for(workspace)


def local_task_template(root, task):
    templates = Path(__file__).resolve().parents[1] / "configs/tasks"
    source, = templates.glob(f"{task}_*.yaml")
    path = root / "configs/tasks" / source.name
    path.parent.mkdir(parents=True)
    template = yaml.safe_load(source.read_text(encoding="utf-8"))
    template["scenario"]["executor"] = "docker"
    # Test direct custom-YAML preparation and leaf replay without the multi-run schedule.
    template.pop("acceptance")
    template.pop("harnesses")
    template["methods"] = {"build_plan": "decoding_plan"} if task == "tiger" else {}
    path.write_text(yaml.safe_dump(template), encoding="utf-8")
    return path


@pytest.mark.parametrize("task", ["hstu", "tiger"])
def test_one_cli_run_prepares_and_launches_requested_yaml(tmp_path, monkeypatch, task):
    from openrse.execution import ExecutionModule
    from openrse.runtime.budget import BudgetExceeded

    _, installed, trained = mock_upstream(tmp_path, monkeypatch, task)
    path = local_task_template(tmp_path, task)
    assert load_config(path).prepare_root == tmp_path
    if task == "tiger":
        # Simulate prepared weights left by an earlier experiment.
        preparation.prepare(tmp_path, task, Path(sys.executable))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["budget"]["max_rounds"] = 4
    raw.setdefault("methods", {})["resolve_scope"] = "open"
    raw["scenario"].setdefault("constraints", []).append("Use only training observations.")
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    original = path.read_bytes()
    interpreter = tmp_path / "task-python"
    interpreter.touch()
    monkeypatch.setenv("OPENRSE_API_KEY", "local-test-key")
    monkeypatch.setattr("openrse.runtime.credentials.load_credentials", lambda: None)
    monkeypatch.setattr("openrse.runtime.isolation.check_source_runtime", lambda *, gpu: None)
    monkeypatch.setattr("openrse.runtime.workspace.runtime_manifest", lambda: {})
    monkeypatch.setattr("openrse.runtime.jobs.device_path", lambda name: tmp_path / "device.lock")
    visits = []

    def stop_at_first_experiment(self, plan, ctx):
        visits.append((plan.kind, ctx.run_dir))
        raise BudgetExceeded("Test budget ends at first GPU dispatch.")

    monkeypatch.setattr(ExecutionModule, "run", stop_at_first_experiment)
    assert cli.main(["run", "--config", str(path), "--task-python", str(interpreter),
                     "--model", "openai/test-model"]) == 0
    run_dir, = (tmp_path / "runs").iterdir()
    assert visits == [("baseline", run_dir)]
    config = load_config(run_dir / "config.resolved.yaml")
    assert config.prepare_root is None
    assert config.model.model_name == "openai/test-model"
    assert config.budget.max_rounds == 4 and config.methods.resolve_scope == "open"
    assert "Use only training observations." in config.scenario.constraints
    assert config.scenario.python == str(interpreter)
    assert get_adapter(task).inspect(config.scenario)["ready"]
    assert path.read_bytes() == original
    assert installed == [task]
    assert trained == (["tiger"] if task == "tiger" else [])


@pytest.mark.parametrize("invalid", ["model", "method"])
def test_invalid_yaml_fails_before_any_preparation(tmp_path, monkeypatch, invalid, capsys):
    path = local_task_template(tmp_path, "hstu")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if invalid == "method":
        raw["model"]["backend"] = "scripted"
        raw["methods"] = {"resolve_scope": "missing-method"}
    else:
        raw["model"]["model_name"] = "openai/YOUR_MODEL_ID"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr("openrse.runtime.credentials.load_credentials", lambda: None)
    monkeypatch.delenv("OPENRSE_MODEL", raising=False)
    monkeypatch.setattr(preparation, "public_tree", lambda root: pytest.fail("unexpected preparation"))
    assert cli.main(["run", "--config", str(path)]) == 1
    assert ("model" if invalid == "model" else "missing-method") in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(("task", "invalid_protocol", "error"), [
    ("hstu", "autorse-public-v2-hstu-small", "Unexpected HSTU evaluation protocol"),
    ("tiger", "beauty-full-validation/beam30/top10/" + "a" * 64, "requires its existing checkpoint"),
])
def test_doctor_preflights_portable_protocol_without_preparing(tmp_path, monkeypatch, capsys,
                                                             task, invalid_protocol, error):
    monkeypatch.setattr("openrse.runtime.isolation.check_source_runtime", lambda *, gpu: None)
    path = local_task_template(tmp_path, task)
    config = load_config(path)
    config.model.backend = "scripted"
    save_config(config, path)
    monkeypatch.setattr(preparation, "public_tree", lambda root: pytest.fail("unexpected download"))
    assert cli.main(["doctor", "--config", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["task_asset_check"] == "on_run"
    assert report["problems"] == [] and report["api_request_sent"] is False
    config.scenario.protocol_id = invalid_protocol
    save_config(config, path)
    assert cli.main(["doctor", "--config", str(path)]) == 1
    assert error in json.loads(capsys.readouterr().out)["problems"][0]
    assert cli.main(["run", "--config", str(path)]) == 1
    assert error in capsys.readouterr().err
    assert {item.name for item in tmp_path.iterdir()} == {"configs"}


def test_yaml_runs_one_baseline_and_one_candidate_then_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("openrse.runtime.isolation.check_source_runtime", lambda *, gpu: None)
    _, installed, _ = mock_upstream(tmp_path, monkeypatch, "hstu")
    template = local_task_template(tmp_path, "hstu")
    config = load_config(template)
    config.model.backend = "scripted"
    config.budget.max_rounds = 1
    config.proposal_count = 1
    save_config(config, template)
    monkeypatch.setattr("openrse.runtime.workspace.runtime_manifest", lambda: {})
    monkeypatch.setattr("openrse.runtime.jobs.device_path", lambda name: tmp_path / "device.lock")
    worker_calls = []

    def run_fixture_job(self, cmd, directory):
        offset = 2 if cmd.argv[1] == "-I" else 1
        if Path(cmd.argv[offset]).name == "worker.py":
            from openrse.runtime.workspace import source_digest
            stage, manifest, workspace, destination, kind, *execution_path = cmd.argv[offset + 1:]
            execution = json.loads(Path(execution_path[0]).read_text()) if execution_path else None
            digest = source_digest(Path(workspace))
            provenance = {"source_protocol": "autorse-isolated-v3", "image_id": "sha256:" + "a" * 64, "view_sha256": "b" * 64}
            worker_calls.append((stage, kind))
            out = Path(destination)
            if stage == "train":
                (out / "checkpoint.pt").write_bytes(b"fixture")
                write_json(out / "training.json", {**provenance, "kind": kind, "trained_source_sha256": digest,
                                                    "checkpoint": file_hash(out / "checkpoint.pt"),
                                                    **({"execution": {"request_sha256": execution["sha256"],
                                                                       "optimizer_steps": 1, "initialization": "fresh"}} if execution else {})})
            else:
                np.savez(out / "validation.npz", ids=[0], top=[np.arange(1, 11)])
                np.savez(out / "truth.npz", ids=[0], labels=[1], items=11)
                write_json(out / "protocol.json", {
                    **provenance, "kind": kind, "protocol": execution["protocol_id"] if execution else json.loads(Path(manifest).read_text())["protocol_id"],
                    "inference_source_sha256": digest,
                    "checkpoint": file_hash(out / "checkpoint.pt"),
                    "predictions": file_hash(out / "validation.npz"),
                    "truth": file_hash(out / "truth.npz"),
                })
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / "command.log"
        log.write_text("fixture", encoding="utf-8")
        write_json(directory / "receipt.json", {"status": "success", "argv": cmd.argv, "returncode": 0})
        return CommandOutcome(0, log, False)

    monkeypatch.setattr(LocalJobRunner, "run", run_fixture_job)
    assert cli.main(["run", "--config", str(template)]) == 0
    run_dir, = (tmp_path / "runs").iterdir()
    summary = json.loads((run_dir / "final/summary.json").read_text())
    assert summary["all_candidates_evaluated"] and summary["candidate_experiments"]["evaluated"] == 1
    from openrse.store import RunStore
    with RunStore(run_dir, create=False) as store:
        diagnosis = store.get("method:001:retrieve_knowledge:task_diagnostics")["output"]["diagnostics"][-1]
    assert "Scripted diagnostic fixture" in diagnosis["summary"]
    assert diagnosis["values"]["missing_evidence"] == ["Live source diagnosis is not exercised by this scripted backend."]
    assert installed == ["hstu"]
    expected = [("train", "baseline"), ("evaluate", "baseline"), ("train", "formal"), ("evaluate", "formal")]
    assert worker_calls == expected
    monkeypatch.setattr(preparation, "public_tree", lambda root: pytest.fail("unexpected preparation"))
    assert cli.main(["resume", "--run-dir", str(run_dir)]) == 0
    assert worker_calls == expected
    assert cli.main(["run", "--config", str(run_dir / "config.resolved.yaml")]) == 0
    assert worker_calls == expected * 2


def test_tiger_preserves_venv_interpreter_on_first_prepare_and_reuse(tmp_path, monkeypatch, request):
    _, _, trained = mock_upstream(tmp_path, monkeypatch, "tiger")
    alias = tmp_path / "venv"
    if os.name == "nt":
        # Junctions exercise the same Path.resolve() bug on Windows without
        # requiring the privilege used for file symlinks. No subprocess runs.
        import _winapi

        target = tmp_path / "runtime"
        target.mkdir()
        (target / "python.exe").touch()
        _winapi.CreateJunction(str(target), str(alias))
        request.addfinalizer(alias.rmdir)
        python = alias / "python.exe"
    else:
        python = alias / "bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        request.addfinalizer(python.unlink)
    assert python.is_file() and python != python.resolve()
    first = preparation.prepare(tmp_path, "tiger", python)
    assert first.scenario.python == str(python)
    assert json.loads(first.scenario.task_manifest.read_text())["python"] == str(python)
    assert preparation.prepare(tmp_path, "tiger", python) == first
    assert trained == ["tiger"]


def test_restore_keeps_recorded_public_protocol(tmp_path, monkeypatch):
    env, _, _ = mock_upstream(tmp_path, monkeypatch, "hstu")
    config = preparation.prepare(tmp_path, "hstu", Path(sys.executable))
    original = config.scenario.task_manifest.read_bytes()
    inputs = env / "datasets/beauty/input"
    inputs.rename(inputs.with_name("previous"))

    def different_install(*_):
        inputs.mkdir()
        (inputs / "metadata.json").write_text("changed data")

    monkeypatch.setattr(preparation, "install_data", different_install)
    with pytest.raises(ValueError, match="manifest differs"):
        preparation.prepare(tmp_path, "hstu", Path(sys.executable))
    assert config.scenario.task_manifest.read_bytes() == original


def test_recover_missing_workspace_without_resetting_user_edits(tmp_path, monkeypatch):
    _, installed, _ = mock_upstream(tmp_path, monkeypatch, "hstu")
    python = Path(sys.executable)
    config = preparation.prepare(tmp_path, "hstu", python)
    model = config.scenario.repository / "model.json"
    model.unlink()
    assert preparation.prepare(tmp_path, "hstu", python) == config
    assert installed == ["hstu"] and json.loads(model.read_text()) == {"num_blocks": 4}
    model.write_text('{"num_blocks":3}')
    with pytest.raises(ValueError, match="baseline settings"):
        preparation.prepare(tmp_path, "hstu", python)
    assert json.loads(model.read_text()) == {"num_blocks": 3}


def test_tiger_canonical_configuration_and_training_receipt_are_verified(tmp_path, monkeypatch):
    _, _, trained = mock_upstream(tmp_path, monkeypatch, "tiger")
    python = Path(sys.executable)
    preparation.prepare(tmp_path, "tiger", python)
    config_path = tmp_path / "configs/tasks/tiger_beauty.yaml"
    original = config_path.read_bytes()
    raw = yaml.safe_load(original)
    raw["scenario"]["adapter"] = "demo"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned TIGER"):
        preparation.prepare(tmp_path, "tiger", python)
    config_path.write_bytes(original)
    (tmp_path / "tasks/tiger_beauty/tiger.pt").write_bytes(b"stale checkpoint")
    with pytest.raises(ValueError, match="training receipt"):
        preparation.prepare(tmp_path, "tiger", python)
    assert trained == ["tiger"]


def test_prepare_tiger_command_keeps_one_template_for_both_asset_modes(tmp_path, monkeypatch):
    from openrse.tasks.tiger import prepare as tiger_prepare

    env, installed, trained = mock_upstream(tmp_path, monkeypatch, "tiger")
    monkeypatch.setattr(tiger_prepare, "public_tree", lambda _: tmp_path / "vendor/AutoRSE")
    argv = ["prepare-tiger", "--root", str(tmp_path), "--python", sys.executable]
    assert cli.main(argv) == 0
    template = tmp_path / "configs/tasks/tiger_beauty.yaml"
    original = template.read_bytes()
    inputs = env / "datasets/beauty/input"
    monkeypatch.setattr(tiger_prepare, "BEAUTY_INPUT_SHA256", tiger_prepare.input_fingerprint(inputs))
    assert cli.main([*argv, "--training-mode", "retrain"]) == 0
    assert template.read_bytes() == original
    assert list((tmp_path / "configs").rglob("*.yaml")) == [template]
    assert (tmp_path / "tasks/tiger_beauty/retrain-v1/task.json").is_file()
    assert installed == trained == ["tiger"]


def test_orphaned_tiger_training_is_not_replayed(tmp_path, monkeypatch):
    _, installed, trained = mock_upstream(tmp_path, monkeypatch, "tiger")
    marker = tmp_path / "tasks/tiger_beauty/training.started.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"state":"unknown"}')
    with pytest.raises(ValueError, match="reconcile"):
        preparation.prepare(tmp_path, "tiger", Path(sys.executable))
    assert not installed and not trained


def test_public_tree_clones_into_new_root_and_rejects_extra_baseline_files(tmp_path, monkeypatch):
    source = tmp_path / "upstream"
    base = source / "benchmark/tasks/hstu_task/environment/baseline"
    base.mkdir(parents=True)
    (base / "train.py").write_text("pass")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(source), "-c", "user.name=test", "-c", "user.email=test@local",
         "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"],
        check=True,
    )
    pin = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(preparation, "REVISION", pin)
    run = subprocess.run

    def local_git(argv, **kwargs):
        if argv[1] == "clone":
            argv = ["git", "clone", str(source), argv[-1]]
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", local_git)
    root = tmp_path / "fresh/workspace"
    tree = preparation.public_tree(root)
    (tree / base.relative_to(source) / "extra.py").write_text("pass")
    with pytest.raises(ValueError, match="Unexpected untracked file"):
        preparation.public_tree(root)
