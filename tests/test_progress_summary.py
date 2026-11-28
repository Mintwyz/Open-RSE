"""Progress must explain execution without conflating completion and improvement."""

import json
from pathlib import Path

import pytest

from openrse.cli import main
from openrse.config import load_config, save_config
from openrse.contracts import AgentTaskResult
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.agent_runner import FakeAgentRunner
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner
from openrse.workflow import step


PROJECT = Path(__file__).resolve().parents[1]


def config_for(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    config.run_root = tmp_path / "runs"
    config.budget.max_rounds = 2
    return config


def test_cli_two_round_progress_on_stderr_and_json_summary_on_stdout(tmp_path, capsys):
    config = config_for(tmp_path)
    path = tmp_path / "demo.yaml"
    save_config(config, path)
    assert main(["run", "--config", str(path)]) == 0
    output = capsys.readouterr()
    summary = json.loads(output.out)
    assert summary["controller_status"] == "completed"
    assert summary["candidate_experiments"] == {
        "planned": 2, "recorded": 2, "succeeded": 2, "failed": 0, "evaluated": 2,
    }
    assert summary["all_candidates_evaluated"] is True
    assert summary["baseline_comparison"]["improved"] is True
    assert "round=001 step=analyze_repository status=running" in output.err
    assert "round=002 step=apply_update status=success elapsed=" in output.err
    assert "[OpenRSE]" not in output.out


def test_completed_controller_reports_second_candidate_failure(tmp_path, monkeypatch):
    original_run = FakeAgentRunner.run

    def fail_second(self, request):
        if request.task_id == "exp-002-analyze":
            return AgentTaskResult(task_id=request.task_id, status="failed", error="Intentional failure",
                                   diagnostics={"termination": "InvalidSubmission", "attempts": [
                                       {"status": "rejected", "issue": {"code": "missing_artifact",
                                        "field": "data.files[0]"}}]})
        return original_run(self, request)

    monkeypatch.setattr(FakeAgentRunner, "run", fail_second)
    run_dir = tmp_path / "run"
    summary = ResearchOrchestrator(config_for(tmp_path), run_dir).run()
    assert summary["controller_status"] == "completed"
    assert summary["candidate_experiments"] == {
        "planned": 2, "recorded": 2, "succeeded": 1, "failed": 1, "evaluated": 1,
    }
    assert summary["all_candidates_evaluated"] is False
    assert summary["champion"] == "exp-001"
    with RunStore(run_dir, create=False) as store:
        failure = store.get("step:002:analyze_repository")
        assert failure["agent_diagnostic"]["handoff"]["termination"] == "InvalidSubmission"
        evidence = store.get("step:002:select_evidence")["output"]
        rejected = next(item for item in evidence["process"] if item["values"]["step"] == "analyze_repository")
        assert rejected["values"]["agent_diagnostic"]["handoff"]["attempts"][0]["issue"]["code"] == "missing_artifact"
    report = (run_dir / "final/report.md").read_text(encoding="utf-8")
    assert "Candidate evaluations: 1/2" in report
    assert "exp-002: failed" in report


def test_valid_negative_result_is_evaluated_but_not_an_improvement(tmp_path, monkeypatch):
    original_complete = DemoReasoner.complete

    def use_negative_direction(self, task, payload, response_type):
        result = original_complete(self, task, payload, response_type)
        if task == "build_plan":
            return result.model_copy(update={"changes": {"learning_rate": 0.005}})
        return result

    monkeypatch.setattr(DemoReasoner, "complete", use_negative_direction)
    config = config_for(tmp_path)
    config.budget.max_rounds = 1
    summary = ResearchOrchestrator(config, tmp_path / "run").run()
    assert summary["candidate_experiments"]["succeeded"] == 1
    assert summary["candidate_experiments"]["evaluated"] == 1
    assert summary["all_candidates_evaluated"] is True
    assert summary["baseline_comparison"]["improved"] is False
    assert summary["baseline_comparison"]["delta"] == 0
    assert summary["champion"] == "baseline"


def test_step_progress_cache_and_failure_do_not_replay_or_echo_exception(tmp_path, capsys):
    calls = []
    with RunStore(tmp_path / "run") as store:
        action = lambda: calls.append(True) or {"value": 1}
        assert step(store, "001", "retrieve_knowledge", action) == {"value": 1}
        assert step(store, "001", "retrieve_knowledge", action) == {"value": 1}
        assert len(calls) == 1
        assert len(store.events()) == 2

        def fail():
            raise RuntimeError("private-api-key")

        with pytest.raises(RuntimeError):
            step(store, "001", "generate_proposals", fail)
    output = capsys.readouterr()
    assert output.out == ""
    assert "status=cached" in output.err
    assert "step=generate_proposals status=failed elapsed=" in output.err
    assert "private-api-key" not in output.err
