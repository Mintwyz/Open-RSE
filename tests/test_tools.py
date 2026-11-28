import json
import os
import sys
import time

import pytest

from openrse.contracts import CommandSpec
from openrse.runtime.budget import BudgetLedger
from openrse.store import RunStore
from openrse.runtime.jobs import InterruptedJobError, LocalJobRunner
from openrse.runtime.workspace import copy_workspace, source_digest


def test_command_success_failure_and_receipt_reuse(tmp_path):
    with RunStore(tmp_path / "run") as store:
        runner = LocalJobRunner(BudgetLedger(store))
        script = "from pathlib import Path; p=Path('counter'); p.write_text(p.read_text()+'x' if p.exists() else 'x'); print('done')"
        command = CommandSpec(argv=[sys.executable, "-c", script], cwd=tmp_path)
        output = runner.run(command, tmp_path / "job")
        assert output.returncode == 0
        assert "done" in output.log_path.read_text()
        assert runner.run(command, tmp_path / "job") == output
        assert (tmp_path / "counter").read_text() == "x"
        failed = runner.run(CommandSpec(argv=[sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path), tmp_path / "fail")
        assert failed.returncode == 3 and not failed.timed_out
        with pytest.raises(InterruptedJobError, match="different command"):
            runner.run(command.model_copy(update={"argv": [sys.executable, "-V"]}), tmp_path / "job")


def test_timeout_and_unknown_receipt_are_not_repeated(tmp_path):
    with RunStore(tmp_path / "run") as store:
        runner = LocalJobRunner(BudgetLedger(store))
        command = CommandSpec(argv=[sys.executable, "-c", "import time; time.sleep(10)"], cwd=tmp_path, timeout_seconds=1)
        outcome = runner.run(command, tmp_path / "timeout")
        assert outcome.timed_out and outcome.returncode != 0
        receipt_path = tmp_path / "timeout" / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["status"] = "running"
        receipt_path.write_text(json.dumps(receipt))
        with pytest.raises(InterruptedJobError, match="has not completed"):
            runner.run(command, tmp_path / "timeout")


def test_copy_and_digest_preserve_source_and_ignore_outputs(tmp_path):
    source, target = tmp_path / "source", tmp_path / "copy"
    source.mkdir()
    (source / "model.json").write_text('{"learning_rate": 0.1}')
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "a.pyc").write_bytes(b"cached")
    original = source_digest(source)
    assert copy_workspace(source, target) == target
    assert source_digest(target) == original
    assert not (target / "__pycache__").exists()
    (target / "model.json").write_text('{"learning_rate": 0.2}')
    assert source_digest(source) == original
    assert source_digest(target) != original
    (source / "outputs").mkdir()
    (source / "outputs" / "checkpoint").write_bytes(b"weights")
    assert source_digest(source) == original
    with pytest.raises(ValueError, match="inside its source"):
        copy_workspace(source, source / "nested")


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group semantics")
def test_timeout_kills_child_even_when_group_leader_exits_first(tmp_path):
    child = "import signal,time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(1.5); Path('orphan').write_text('alive')"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(10)"
    with RunStore(tmp_path / "run") as store:
        runner = LocalJobRunner(BudgetLedger(store))
        outcome = runner.run(CommandSpec(argv=[sys.executable, "-c", parent], cwd=tmp_path, timeout_seconds=1), tmp_path / "job")
        assert outcome.timed_out
        time.sleep(1)
        assert not (tmp_path / "orphan").exists()

def test_formal_job_strips_configured_credentials(tmp_path,monkeypatch):
    monkeypatch.setenv("SECRET_TEST_PROVIDER","test-only")
    with RunStore(tmp_path / "run") as store:
        command = CommandSpec(argv=[sys.executable,"-c",
            "import os; assert 'SECRET_TEST_PROVIDER' not in os.environ"], cwd=tmp_path)
        assert LocalJobRunner(BudgetLedger(store),("SECRET_TEST_PROVIDER",)).run(command,tmp_path/"training").returncode == 0

def test_detached_training_rejoins_same_child_after_controller_exit(tmp_path):
    import subprocess
    from openrse.runtime.jobs import _read_receipt
    directory = tmp_path / "training"
    command = CommandSpec(argv=[sys.executable, "-c",
        "import time; from pathlib import Path; p=Path('count'); p.write_text(p.read_text()+'x' if p.exists() else 'x'); time.sleep(2)"],
        cwd=tmp_path)
    controller = subprocess.Popen([sys.executable,"-c",
        "from pathlib import Path; from openrse.store import RunStore; "
        "from openrse.runtime.budget import BudgetLedger; from openrse.runtime.jobs import LocalJobRunner; "
        "from openrse.contracts import CommandSpec; "
        f"store=RunStore(Path({str(tmp_path/'run')!r})); "
        f"LocalJobRunner(BudgetLedger(store)).run(CommandSpec.model_validate_json({command.model_dump_json()!r}),Path({str(directory)!r}))"])
    try:
        until = time.monotonic()+15
        while not (tmp_path/"count").exists() and time.monotonic()<until:
            time.sleep(0.05)
        assert (tmp_path/"count").exists()
        original = _read_receipt(directory/"receipt.json")
    finally:
        controller.kill()
        controller.wait()
    with RunStore(tmp_path/"run") as store:
        assert LocalJobRunner(BudgetLedger(store)).run(command,directory).returncode==0
    assert _read_receipt(directory/"receipt.json")["owner_token"] == original["owner_token"]
    assert (tmp_path/"count").read_text()=="x"
