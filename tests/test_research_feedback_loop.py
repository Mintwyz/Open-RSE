"""Exercise both transitions using the normal 01/02/03 controller and real local jobs."""
import json
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.config import load_config
from openrse.contracts import CapabilityUpdate, UpdateReceipt
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.agent_runner import FakeAgentRunner
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner
from test_execution_methods import PROJECT


@pytest.mark.parametrize("first", ["failed", "measured"])
def test_unpromoted_experiment_reaches_next_proposal_without_memory(tmp_path, monkeypatch, first):
    config = load_config(PROJECT / "configs/demo.yaml")
    config.scenario.source_mode = "source"
    config.budget.max_rounds = 2
    config.proposal_count = 1
    config.max_execution_attempts = 1
    config.methods.distill_experience = "facts_only"
    config.methods.apply_update = "record_trial"
    trials = []

    class Planner(DemoReasoner):
        def complete(self, task, payload, response_type):
            output = super().complete(task, payload, response_type)
            if task == "generate_proposals":
                trials.append(payload["previous_trial"])
            elif task == "build_plan":
                prior = payload["previous_trial"]
                output.changes = {"learning_rate": 0.001 if prior is None else
                                  (0.08 if prior["status"] == "failed" else 0.09)}
            return output

    class Worker(FakeAgentRunner):
        def run(self, request):
            if first == "failed" and request.task_id == "exp-001-implement-0":
                from openrse.contracts import AgentTaskResult
                return AgentTaskResult(task_id=request.task_id, status="failed", diagnostics={"termination": "LimitsExceeded"})
            return super().run(request)

    registry = build_registry()
    registry.register("apply_update", "record_trial", lambda shared: lambda request:
                      UpdateReceipt(after_version=0, updates=[CapabilityUpdate(target="trial_log", version=request.result.experiment_id)]))
    monkeypatch.setattr("openrse.orchestrator.DemoReasoner", Planner)
    monkeypatch.setattr("openrse.orchestrator.FakeAgentRunner", Worker)
    folder = tmp_path / "study"
    result = ResearchOrchestrator(config, folder, registry=registry).run()
    with RunStore(folder, create=False) as store:
        assert len(trials) == 2 and trials[0] is None
        assert trials[1]["experiment_id"] == "exp-001" and trials[1]["disposition"] == first
        assert bool(trials[1]["metrics"]) == (first == "measured")
        assert trials[1]["attempt_count"] == 1
        if first == "failed":
            assert trials[1]["diagnostic"]["termination"] == "LimitsExceeded"
        else:
            assert "model.json" in trials[1]["changed_files"]
        context = store.get("round:002:context")
        assert not context["memories"] and context["champion"]["experiment_id"] == "baseline"
        assert context["capabilities"]["trial_log"]["version"] == "exp-001"
        candidate = store.get("result:exp-002")
        assert candidate["disposition"] == "measured" and result["candidate_experiments"]["recorded"] == 2
        actual = json.loads((Path(candidate["artifacts"]["workspace"]) / "model.json").read_text())
        assert actual["learning_rate"] == (0.08 if first == "failed" else 0.09)
