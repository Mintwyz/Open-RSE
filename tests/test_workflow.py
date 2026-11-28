"""Exercise a full offline research loop with real subprocess measurements."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from openrse.config import load_config
from openrse.contracts import AgentTaskResult, CommandSpec
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.agent_runner import FakeAgentRunner
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner, DemoTaskAdapter
from openrse.runtime.workspace import copy_workspace, source_digest


PROJECT = Path(__file__).resolve().parents[1]
REQUIRED_STEPS = {
    "resolve_scope", "retrieve_knowledge", "generate_proposals", "select_proposal", "build_plan",
    "analyze_repository", "implement_and_check", "run_training", "evaluate", "analyze_result",
    "select_evidence", "distill_experience", "apply_update",
}


def demo_config(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    config.run_root = tmp_path
    config.budget.max_rounds = 2
    return config


def test_two_rounds_measure_improvements_cover_workflow_and_reuse_memory(tmp_path, monkeypatch):
    original_complete = DemoReasoner.complete
    analysis_payloads = []

    def capture_analysis(self, task, payload, response_type):
        if task == "analyze_result":
            analysis_payloads.append(payload)
        return original_complete(self, task, payload, response_type)

    monkeypatch.setattr(DemoReasoner, "complete", capture_analysis)
    config = demo_config(tmp_path)
    original_hash = source_digest(config.scenario.repository)
    run_dir = tmp_path / "run"
    summary = ResearchOrchestrator(config, run_dir).run()

    with RunStore(run_dir, create=False) as store:
        baseline = store.get("result:baseline")
        first = store.get("result:exp-001")
        second = store.get("result:exp-002")
        assert all(result["status"] == "success" for result in (baseline, first, second))
        assert second["metrics"]["mse"] < first["metrics"]["mse"] < baseline["metrics"]["mse"]
        assert summary["champion"] == "exp-002"
        assert summary["metrics"] == second["metrics"]
        for round_id in ("001", "002"):
            completed = [
                event["details"]["step"] for event in store.events()
                if event["kind"] == "step"
                and event["details"]["round_id"] == round_id
                and event["details"]["status"] == "success"
            ]
            assert set(completed) == REQUIRED_STEPS
            assert len(completed) == len(REQUIRED_STEPS)
        next_context = store.get("round:002:context")
        assert next_context["memory_version"] == 1
        assert [record["memory_id"] for record in next_context["memories"]] == ["memory-exp-001"]
        assert len(store.memories()) == 2
    assert len(analysis_payloads) == 2
    for payload, round_id in zip(analysis_payloads, ("001", "002")):
        plan = json.loads((run_dir / "rounds" / round_id / "plan.json").read_text(encoding="utf-8"))
        assert payload["proposal"] == plan["proposal"]
        assert payload["proposal"]["hypothesis"]
    # Fake research decisions still execute actual Python training and prediction commands.
    training_receipt = json.loads((run_dir / "rounds/001/training/receipt.json").read_text())
    assert training_receipt["returncode"] == 0
    assert (run_dir / "rounds/001/artifacts/checkpoint.json").is_file()
    assert source_digest(config.scenario.repository) == original_hash


def test_completed_resume_does_not_repeat_calls_steps_or_training(tmp_path, monkeypatch):
    config = demo_config(tmp_path)
    run_dir = tmp_path / "run"
    first_summary = ResearchOrchestrator(config, run_dir).run()
    with RunStore(run_dir, create=False) as store:
        original_events = store.events()
        original_budget = store.get("budget")
        original_memories = store.memories()
    prediction = run_dir / "rounds/002/artifacts/predictions.json"
    original_prediction_time = prediction.stat().st_mtime_ns

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Completed resume must not invoke a research model or training task")

    monkeypatch.setattr(DemoReasoner, "complete", unexpected_call)
    monkeypatch.setattr(DemoTaskAdapter, "training_command", unexpected_call)
    assert ResearchOrchestrator(config, run_dir).run() == first_summary
    with RunStore(run_dir, create=False) as store:
        assert store.get("status") == "completed"
        assert store.events() == original_events
        assert store.get("budget") == original_budget
        assert store.memories() == original_memories
    assert prediction.stat().st_mtime_ns == original_prediction_time


def test_later_training_failure_keeps_earlier_champion_and_updates_experience(tmp_path, monkeypatch):
    config = demo_config(tmp_path)
    original_training = DemoTaskAdapter.training_command

    def fail_second_candidate(self, scenario, plan, workspace, artifacts):
        if plan.experiment_id == "exp-002":
            return CommandSpec(argv=[sys.executable, "-c", "raise RuntimeError('intentional failure')"],
                               cwd=workspace, timeout_seconds=10)
        return original_training(self, scenario, plan, workspace, artifacts)

    monkeypatch.setattr(DemoTaskAdapter, "training_command", fail_second_candidate)
    run_dir = tmp_path / "run"
    summary = ResearchOrchestrator(config, run_dir).run()
    assert summary["champion"] == "exp-001"
    with RunStore(run_dir, create=False) as store:
        failed = store.get("result:exp-002")
        assert failed["status"] == "failed"
        assert failed["metrics"] == {}
        assert failed["analysis"]["hypothesis_verdict"] == "inconclusive"
        assert store.get("champion")["experiment_id"] == "exp-001"
        memory = next(record for record in store.memories() if record["source_experiment"] == "exp-002")
        assert memory["status"] == "tentative"
        evidence = json.loads(Path(memory["evidence"][0]).read_text(encoding="utf-8"))
        assert evidence["status"] == "failed"
        for name in ("select_evidence", "distill_experience", "apply_update"):
            assert store.get(f"step:002:{name}")["status"] == "success"
        skipped = {
            event["details"]["step"] for event in store.events()
            if event["kind"] == "step" and event["details"]["round_id"] == "002"
            and event["details"]["status"] == "skipped"
        }
        assert skipped == {"evaluate", "analyze_result"}
    assert "exp-002: failed" in (run_dir / "final/report.md").read_text(encoding="utf-8")


def test_final_export_matches_measured_candidate_source_and_artifacts(tmp_path):
    config = demo_config(tmp_path)
    run_dir = tmp_path / "run"
    ResearchOrchestrator(config, run_dir).run()
    candidate = json.loads((run_dir / "final/candidate.json").read_text(encoding="utf-8"))
    assert source_digest(run_dir / "final/source") == candidate["code_version"]
    for name, original_path in candidate["artifacts"]["files"].items():
        exported = run_dir / "final" / Path(original_path).name
        assert hashlib.sha256(exported.read_bytes()).hexdigest() == candidate["artifacts"]["hashes"][name]
    # The final metric is recomputable from exported predictions, rather than a fake model's claim.
    assert DemoTaskAdapter().read_evaluation(run_dir / "final") == candidate["metrics"]


@pytest.mark.parametrize("relative_path", ["source/model.json", "predictions.json"])
def test_completed_resume_rejects_tampered_final_export(tmp_path, relative_path):
    config = demo_config(tmp_path)
    run_dir = tmp_path / "run"
    ResearchOrchestrator(config, run_dir).run()
    (run_dir / "final" / relative_path).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        ResearchOrchestrator(config, run_dir).run()


def test_failed_repository_subagent_marks_step_failed_and_never_trains_candidate(tmp_path, monkeypatch):
    config = demo_config(tmp_path)
    config.budget.max_rounds = 1
    original_runner = FakeAgentRunner.run
    original_training = DemoTaskAdapter.training_command
    trained_experiments = []

    def fail_analysis(self, request):
        if request.role == "repo_analyzer":
            return AgentTaskResult(task_id=request.task_id, status="failed", error="Intentional analyzer failure")
        return original_runner(self, request)

    def record_training(self, scenario, plan, workspace, artifacts):
        trained_experiments.append(plan.experiment_id)
        return original_training(self, scenario, plan, workspace, artifacts)

    monkeypatch.setattr(FakeAgentRunner, "run", fail_analysis)
    monkeypatch.setattr(DemoTaskAdapter, "training_command", record_training)
    run_dir = tmp_path / "run"
    summary = ResearchOrchestrator(config, run_dir).run()
    assert trained_experiments == ["baseline"]
    assert summary["champion"] == "baseline"
    with RunStore(run_dir, create=False) as store:
        assert store.get("step:001:analyze_repository")["status"] == "failed"
        assert store.get("result:exp-001")["status"] == "failed"
        assert store.get("result:exp-001")["metrics"] == {}
        assert store.get("champion")["experiment_id"] == "baseline"
        assert store.get("step:001:apply_update")["status"] == "success"
        steps = [event["details"] for event in store.events()
                 if event["kind"] == "step" and event["details"]["round_id"] == "001"]
        assert not any(event["step"] == "analyze_repository" and event["status"] == "success" for event in steps)
        assert any(event["step"] == "run_training" and event["status"] == "skipped" for event in steps)


def test_demo_constraints_reject_added_module_that_could_shadow_stdlib(tmp_path):
    config = demo_config(tmp_path)
    workspace = copy_workspace(config.scenario.repository, tmp_path / "candidate")
    (workspace / "json.py").write_text("# An extra importable source file is outside the allowed change.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="add or remove source files"):
        DemoTaskAdapter().validate_changes(config.scenario.repository, workspace)

@pytest.mark.parametrize("failure", ["analyze_result", "distill_experience"])
def test_postprocessing_failure_exports_best_measurement(tmp_path, monkeypatch, failure):
    original = DemoReasoner.complete
    def inject(self, task, payload, response_type):
        if task == failure:
            raise ValueError("injected reasoning failure")
        return original(self, task, payload, response_type)
    monkeypatch.setattr(DemoReasoner, "complete", inject)
    config = demo_config(tmp_path)
    config.budget.max_rounds = 1
    controller = ResearchOrchestrator(config, tmp_path / "run")
    summary = controller.run()
    assert summary["controller_status"] == "partial"
    assert summary["champion"] == "exp-001"
    assert DemoTaskAdapter().read_evaluation(tmp_path / "run/final") == summary["metrics"]
    assert controller.run() == summary


def test_resume_publishes_after_crash_without_reentering_research(tmp_path, monkeypatch):
    config = demo_config(tmp_path)
    config.budget.max_rounds = 1
    controller = ResearchOrchestrator(config, tmp_path / "run")
    with monkeypatch.context() as patch:
        def lose_controller(store, summary):
            raise KeyboardInterrupt
        patch.setattr(RunStore, "finish_run", lose_controller)
        with pytest.raises(KeyboardInterrupt):
            controller.run()
    with RunStore(controller.run_dir, create=False) as store:
        assert store.get("export_reason") == "max_rounds"
        budget = store.get("budget")
        events = store.events()
    def forbid_research(*args):
        pytest.fail("Resume re-entered the research workflow during final publication")
    monkeypatch.setattr(controller, "_context", forbid_research)
    assert controller.run()["budget"] == budget
    with RunStore(controller.run_dir, create=False) as store:
        assert store.get("status") == "completed"
        assert store.events() == events
