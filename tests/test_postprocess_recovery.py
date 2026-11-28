"""Exercise explicit post-measurement recovery through the ordinary CLI."""

import json
from pathlib import Path

import pytest
from openrse.cli import main
from openrse.config import load_config
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner
from openrse.runtime.jobs import LocalJobRunner


@pytest.fixture(autouse=True)
def freeze_test_release(monkeypatch):
    # Parallel development of unrelated packages must not change this fixture's release mid-run.
    from openrse.runtime.workspace import runtime_manifest

    frozen = runtime_manifest()
    monkeypatch.setattr("openrse.runtime.workspace.runtime_manifest", lambda: frozen)
    monkeypatch.setattr("openrse.postprocess.runtime_manifest", lambda: frozen)


@pytest.mark.parametrize("failure", ["analysis", "distillation", "interrupt"])
def test_postprocess_recovers_only_unfinished_operations(tmp_path, monkeypatch, failure):
    config = load_config(Path("configs/demo.yaml"))
    config.budget.max_rounds = 1
    run = tmp_path / "run"
    original = DemoReasoner.complete

    def fail(self, task, payload, response_type):
        if failure == "interrupt" and task == "analyze_result":
            raise KeyboardInterrupt
        if task == {"analysis": "analyze_result", "distillation": "distill_experience"}.get(failure):
            raise ValueError("test error")
        return original(self, task, payload, response_type)

    monkeypatch.setattr(DemoReasoner, "complete", fail)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            ResearchOrchestrator(config, run).run()
    else:
        ResearchOrchestrator(config, run).run()
    with RunStore(run, create=False) as store:
        measurement = store.get("measurement:exp-001:1")
        deadline = store.get("budget")["deadline"]
        assert measurement
        before = store.get("result:exp-001")

    def no_jobs(*args, **kwargs):
        pytest.fail("postprocess must not launch training or evaluation")

    monkeypatch.setattr(LocalJobRunner, "run", no_jobs)
    monkeypatch.setattr(DemoReasoner, "complete", original)
    assert main(["resume", "--run-dir", str(run), "--postprocess"]) == 0
    assert main(["resume", "--run-dir", str(run), "--postprocess"]) == 0
    with RunStore(run, create=False) as store:
        assert store.get("budget")["deadline"] == deadline
        assert store.get("measurement:exp-001:1") == measurement
        assert store.get("round:001:complete")
        assert store.get("memory_version") == 1
        completed = [e for e in store.events() if e["kind"] == "postprocess_completed"]
        assert len(completed) == 1
        result = store.get("result:exp-001")
        assert result["metrics"] == measurement["metrics"]
        if before:
            assert before == result
        receipt = store.get("postprocess:exp-001")
        assert receipt["analysis"]["summary"] and receipt["measurement"] == measurement
        if failure == "distillation":
            assert "analyze_result" not in receipt["steps"]
    assert json.loads((run / "postprocess/summary.json").read_text())["complete"]


def test_postprocess_refuses_unreconciled_provider_request(tmp_path, monkeypatch):
    config = load_config(Path("configs/demo.yaml"))
    config.budget.max_rounds = 1
    run = tmp_path / "run"
    original = DemoReasoner.complete

    def interrupt(self, task, payload, response):
        if task == "analyze_result":
            raise KeyboardInterrupt
        return original(self, task, payload, response)

    monkeypatch.setattr(DemoReasoner, "complete", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ResearchOrchestrator(config, run).run()
    with RunStore(run) as store, store.locked():
        store.set("call:unknown", {"round": "001", "step": "analyze_result", "status": "unknown"})
        before = store.get("budget")
    assert main(["resume", "--run-dir", str(run), "--postprocess"]) == 1
    with RunStore(run, create=False) as store:
        assert before == store.get("budget")
        assert store.get("postprocess:exp-001") is None


def test_distillation_repair_reopens_only_unstarted_rounds(tmp_path, monkeypatch):
    config = load_config(Path("configs/demo.yaml"))
    config.budget.max_rounds = 2
    run = tmp_path / "run"
    original = DemoReasoner.complete

    def fail(self, task, payload, response):
        if task == "distill_experience":
            raise ValueError("distill failed")
        return original(self, task, payload, response)

    monkeypatch.setattr(DemoReasoner, "complete", fail)
    before = ResearchOrchestrator(config, run).run()
    assert before["stop_reason"] == "evolution_failed"
    monkeypatch.setattr(DemoReasoner, "complete", original)
    assert main(["resume", "--run-dir", str(run), "--postprocess"]) == 0
    with RunStore(run, create=False) as store:
        assert store.get("status") == "postprocess_ready"
        measured = store.get("measurement:exp-001:1")
        assert not store.get("result:exp-002")
    assert main(["resume", "--run-dir", str(run)]) == 0
    with RunStore(run, create=False) as store:
        assert store.get("summary")["all_candidates_evaluated"]
        assert store.get("round:002:complete") and store.get("measurement:exp-001:1") == measured
    assert json.loads((run / "postprocess/exports/before-round-001/summary.json").read_text()) == before

def test_postprocess_image_scope_only_when_source_reasoner_is_actually_called(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from openrse.postprocess import PostprocessAgentRunner
    from openrse.runtime.agent_runner import MiniAgentRunner
    events=[]
    @contextmanager
    def scope(store):
        events.append("enter")
        yield
        events.append("exit")
    monkeypatch.setattr("openrse.runtime.isolation.image_scope",scope)
    monkeypatch.setattr(MiniAgentRunner,"run",lambda self,request:events.append("run"))
    runner=PostprocessAgentRunner(None,SimpleNamespace(store={"isolation_images":{"agent":"sha256:test"}}))
    runner.run(SimpleNamespace(role="reasoner",isolated=False))
    assert events==["run"]
    runner.run(SimpleNamespace(role="reasoner",isolated=True))
    assert events==["run","enter","run","exit"]
    runner.ledger.store.clear()
    with pytest.raises(ValueError,match="Missing image"):
        runner.run(SimpleNamespace(role="reasoner",isolated=True))
    assert events==["run","enter","run","exit"]
