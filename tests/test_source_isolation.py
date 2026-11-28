"""Real engine tests opt in on a machine with Docker and the configured images."""
import os
import time
from pathlib import Path

import pytest

from openrse.runtime.environment import IsolatedEnvironment
from openrse.runtime.isolation import Mount, run_isolated


docker_required = pytest.mark.skipif(os.environ.get("OPENRSE_TEST_ISOLATION") != "1", reason="requires Docker daemon")
image = os.environ.get("OPENRSE_AGENT_IMAGE", "python:3.11-slim-bookworm")


@docker_required
def test_container_denies_host_reads_source_writes_and_network(tmp_path, monkeypatch):
    source, output = tmp_path / "workspace", tmp_path / "out"
    source.mkdir()
    output.mkdir()
    (source / "algorithm.py").write_text("def score(): return 1")
    (tmp_path / "private-truth").write_text("hidden")
    monkeypatch.setenv("OPENRSE_TEST_SECRET", "hidden")
    script = """from pathlib import Path
import os,socket
assert 'OPENRSE_TEST_SECRET' not in os.environ
assert not Path('/workspace/../private-truth').exists()
assert not Path('/var/run/docker.sock').exists()
assert Path('/sys/class/net').is_dir()
assert list(Path('/sys/class/net').iterdir()) == [Path('/sys/class/net/lo')]
try: Path('/workspace/algorithm.py').write_text('bad')
except OSError: pass
else: raise AssertionError('source was writable')
Path('/out/prediction').write_text('1')
"""
    run_isolated(["python", "-c", script], [Mount(source, "/workspace"), Mount(output, "/out", True)],
                 cwd="/workspace", gpu=False, image=image, timeout=20, capture_output=True)
    assert (output / "prediction").read_text() == "1"
    assert (tmp_path / "private-truth").read_text() == "hidden"


@docker_required
def test_research_agent_roles_use_separate_inbox(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENRSE_AGENT_IMAGE", image)
    workspace, inbox = tmp_path / "workspace", tmp_path / "inbox"
    workspace.mkdir()
    inbox.mkdir()
    (workspace / "protocol.py").write_text("frozen")
    for role, expected in (("repo_analyzer", False), ("implementer", True)):
        env = IsolatedEnvironment(workspace, inbox, role, timeout=15, deadline=time.monotonic() + 30,
                                  policy={"editable_paths":["*.py"], "protected":["protocol.py"]})
        edit = env.execute({"command": "echo changed > /workspace/algorithm.py"})
        assert (edit["returncode"] == 0) == expected
        assert env.execute({"command": "echo rewrite > protocol.py"})["returncode"] != 0
        result = env.execute({"command": "echo ok > /submission/result.json; test ! -e /workspace/../inbox"})
        assert result["returncode"] == 0
    assert (inbox / "result.json").read_text().strip() == "ok"


def test_mounts_reject_guest_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr("openrse.runtime.isolation._docker_binary", lambda: "docker")
    with pytest.raises(ValueError, match="guest path"):
        run_isolated(["true"], [Mount(tmp_path, "/allowed/../proc")], cwd="/tmp", gpu=False)


@pytest.mark.skipif(os.environ.get("OPENRSE_TEST_GPU_ISOLATION") != "1", reason="requires research image and supported GPU")
def test_isolated_cuda_update():
    outcome = run_isolated(["python", "-c", "import torch; x=torch.tensor(2.,device='cuda',requires_grad=True); (x*x).backward(); assert x.grad.item()==4; print(torch.cuda.get_device_name())"],
                           [], cwd="/tmp", gpu=True, timeout=60, capture_output=True)
    assert outcome.stdout.strip()


@docker_required
def test_native_submission_gate_accepts_isolated_artifact_without_mounting_audit(tmp_path, monkeypatch):
    from minisweagent.exceptions import Submitted
    from openrse.contracts import AgentTask
    from openrse.runtime.context import source_snapshot
    from openrse.runtime.submission import SubmissionGate

    monkeypatch.setenv("OPENRSE_AGENT_IMAGE", image)
    workspace, audit = tmp_path / "source", tmp_path / "agent"
    workspace.mkdir()
    (workspace / "algorithm.py").write_text("pass")
    inbox = audit / "submission"
    inbox.mkdir(parents=True)
    (audit / "trajectory.json").write_text("private")
    request = AgentTask(isolated=True, task_id="inspect", role="repo_analyzer", goal="Inspect code",
                        workspace=workspace, output_dir=audit)
    env = IsolatedEnvironment(workspace, inbox, request.role, 30, time.monotonic() + 45)
    gate = SubmissionGate(env, request, source_snapshot(workspace), (), None, submission_dir=inbox)
    command = """import json
from pathlib import Path
assert not Path('/submission/../trajectory.json').exists()
Path('/submission/check.txt').write_text('compiled')
Path('/submission/result.json').write_text(json.dumps({'task_id':'inspect','summary':'checked','data':{'files':['/workspace/algorithm.py'],'artifacts':['/submission/check.txt']}}))
"""
    import shlex
    log = gate.execute({"command": "cat <<'EOF'\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nEOF"})
    assert log["returncode"] == 0 and not gate.attempts
    with pytest.raises(Submitted):
        gate.execute({"command": "python -c " + shlex.quote(command + "print('written 1590')\n") + " && openrse_submit"})
    assert gate.submission.data["artifacts"] == ["submission/check.txt"]
    assert (audit / "trajectory.json").read_text() == "private"

def test_images_stay_frozen_across_worker_and_fail_on_drift(tmp_path, monkeypatch):
    from openrse.runtime import isolation
    from openrse.store import RunStore

    first, changed = "sha256:" + "a"*64, "sha256:" + "b"*64
    monkeypatch.setattr(isolation, "resolve_image", lambda image: first)
    with RunStore(tmp_path) as store:
        with isolation.image_scope(store):
            assert isolation.research_image() == first
            environment = isolation.image_environment()
            assert environment["OPENRSE_FROZEN_AGENT_IMAGE"] == first
        for key, value in environment.items():
            monkeypatch.setenv(key, value)
        assert isolation.research_image() == first
        monkeypatch.setattr(isolation, "resolve_image", lambda image: changed)
        with pytest.raises(isolation.IsolationUnavailable, match="changed"):
            with isolation.image_scope(store):
                pytest.fail("resume ignored a changed image")


def test_local_executor_pins_worker_runtime_and_rejects_execution_drift(tmp_path, monkeypatch):
    import json
    import sys
    from openrse.config import load_config, archived_config
    from openrse.contracts import CommandSpec
    from openrse.runtime import isolation
    from openrse.runtime.budget import BudgetLedger
    from openrse.store import RunStore
    from openrse.runtime.jobs import LocalJobRunner

    cfg = load_config(Path("configs/tasks/hstu_beauty.yaml"))
    raw = cfg.model_dump(mode="json")
    del raw["scenario"]["executor"]
    assert archived_config(raw).scenario.executor == "docker"
    assert cfg.scenario.executor == "local"
    monkeypatch.setattr(isolation, "resolve_image", lambda *args: pytest.fail("unexpected Docker access"))
    runtime = {"python": sys.executable, "torch": "fixture", "device": "fixture GPU"}
    with RunStore(tmp_path / "run") as store:
        store.set("config", cfg.model_dump(mode="json"))
        with isolation.execution_scope(store, cfg.scenario, runtime):
            command = CommandSpec(argv=[sys.executable, "-c",
                "import json, os; print(os.environ['OPENRSE_EXECUTOR']); print(json.loads(os.environ['OPENRSE_LOCAL_RUNTIME'])['torch'])"],
                cwd=tmp_path, timeout_seconds=20)
            ledger = BudgetLedger(store, max_calls=2, max_cost=None, wall_time_seconds=60)
            outcome = LocalJobRunner(ledger).run(command, tmp_path / "job")
            assert outcome.returncode == 0
            assert outcome.log_path.read_text().splitlines() == ["local", "fixture"]
            receipt = json.loads((tmp_path / "job/receipt.json").read_text())
            assert receipt["executor"] == "local" and receipt["local_runtime"] == runtime and "images" not in receipt
        with pytest.raises(ValueError, match="environment changed"):
            with isolation.execution_scope(store, cfg.scenario, dict(runtime, torch="changed")):
                pytest.fail("changed runtime admitted")
        cfg.scenario.executor = "docker"
        with pytest.raises(ValueError, match="executor differs"):
            with isolation.execution_scope(store, cfg.scenario):
                pytest.fail("changed executor admitted")

@docker_required
def test_guest_exit_cannot_claim_docker_startup_failure():
    result = run_isolated(["python", "-c", "raise SystemExit(125)"], [], cwd="/tmp",
                          gpu=False, image=image, capture_output=True, check=False)
    assert result.returncode == 125
