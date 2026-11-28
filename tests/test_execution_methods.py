"""Execution plugins preserve evidence boundaries and isolate candidate runs."""
import json
from pathlib import Path

import pytest

from openrse.config import load_config
from openrse.contracts import ExperimentPlan, PlanDetails, ProposalSpec, ResearchContext
from openrse.execution import ExecutionModule
from openrse.execution.methods import register_methods
from openrse.methods import MethodRegistry, MethodServices
from openrse.runtime.agent_runner import FakeAgentRunner
from openrse.runtime.budget import BudgetLedger
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner, DemoTaskAdapter
from openrse.runtime.jobs import LocalJobRunner


PROJECT = Path(__file__).resolve().parents[1]


class RecordingRunner(FakeAgentRunner):
    def __init__(self, ledger):
        super().__init__(ledger)
        self.requests = []

    def run(self, request):
        self.requests.append(request)
        result = super().run(request)
        if request.role == "repo_analyzer":
            result.data["repository_marker"] = request.task_id
        return result


def plan(config, identifier="exp-001", *, kind="formal", rate=0.08):
    return ExperimentPlan(experiment_id=identifier, round_id="001", kind=kind,
        protocol_id=config.scenario.protocol_id,
        proposal=ProposalSpec(proposal_id=identifier, hypothesis="Increase learning rate",
            change_object="model.json:learning_rate", expected_impact="Lower validation MSE",
            verification="Train and evaluate"),
        details=PlanDetails(implementation_task="Change only the learning_rate.",
                            changes={"learning_rate": rate}),
        constraints=["Preserve the task's data protocol.", *config.scenario.constraints])


def services(config, store, adapter=None):
    ledger = BudgetLedger(store)
    runner = RecordingRunner(ledger)
    return MethodServices(config=config, store=store, reasoner=DemoReasoner(ledger),
                          runner=runner, jobs=LocalJobRunner(ledger),
                          adapter=adapter or DemoTaskAdapter())


def test_same_round_probes_and_formal_are_isolated_and_analysis_reaches_implementer(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    with RunStore(tmp_path / "run") as store:
        shared = services(config, store)
        execution = ExecutionModule(shared, register_methods(MethodRegistry()))
        ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario)
        plans = [plan(config, "probe-1", kind="probe", rate=0.08),
                 plan(config, "probe-2", kind="probe", rate=0.12),
                 plan(config, rate=0.16)]
        results = [execution.run(candidate, ctx) for candidate in plans]
        assert all(result.status == "success" for result in results)
        for result in results:
            feedback = {item.kind: item for item in result.analysis.feedback}
            assert feedback["effect"].values["metrics"] == result.metrics
            assert feedback["effect"].values["protocol_id"] == config.scenario.protocol_id
            assert feedback["hypothesis"].values["verdict"] == result.analysis.hypothesis_verdict
            assert feedback["effect"].evidence == [f"experiment:{result.experiment_id}"]
        assert len({result.artifacts.workspace for result in results}) == 3
        assert len({path for result in results for path in result.artifacts.files.values()}) == 6
        for candidate, result in zip(plans, results):
            workspace = result.artifacts.workspace
            assert json.loads((workspace / "model.json").read_text())["learning_rate"] == candidate.details.changes["learning_rate"]
            scope = "001" if candidate.kind == "formal" else f"001:{candidate.experiment_id}"
            assert store.get(f"step:{scope}:evaluate")["status"] == "success"
            assert (workspace.parent / "result.json").is_file()
        assert results[0].artifacts.workspace == store.run_dir / "rounds/001/experiments/probe-1/workspace"
        assert results[2].artifacts.workspace == store.run_dir / "rounds/001/workspace"
        # Successful probes are useful evidence, but cannot become the formal Champion.
        assert not store.update_champion(results[0].model_dump(mode="json"), "min", "mse", config.scenario.protocol_id)
        assert store.get("champion") is None
        assert store.update_champion(results[2].model_dump(mode="json"), "min", "mse", config.scenario.protocol_id)
        assert not store.update_champion(results[1].model_dump(mode="json"), "min", "mse", config.scenario.protocol_id)
        assert store.get("champion")["experiment_id"] == "exp-001"
        implementations = [request for request in shared.runner.requests if request.role == "implementer"]
        assert len(implementations) == 3
        for candidate, request in zip(plans, implementations):
            assert request.context["repository"]["data"]["repository_marker"] == f"{candidate.experiment_id}-analyze"
            assert request.context["constraints"] == list(dict.fromkeys([
                *config.scenario.constraints, *candidate.constraints]))
        count = len(shared.runner.requests)
        assert execution.run(plans[0], ctx) == results[0]
        assert len(shared.runner.requests) == count


@pytest.mark.parametrize("invalid", ["empty", "nan", "bool", "missing_artifact"])
def test_invalid_evaluation_is_failed_before_checkpoint_success(tmp_path, invalid):
    class InvalidAdapter(DemoTaskAdapter):
        def read_evaluation(self, artifacts):
            if invalid == "empty":
                return {}
            if invalid == "nan":
                return {"mse": float("nan")}
            if invalid == "bool":
                return {"mse": True}
            return super().read_evaluation(artifacts)

        def required_artifacts(self):
            return super().required_artifacts() + (["missing.json"] if invalid == "missing_artifact" else [])

    config = load_config(PROJECT / "configs/demo.yaml")
    with RunStore(tmp_path / "run") as store:
        execution = ExecutionModule(services(config, store, InvalidAdapter()), register_methods(MethodRegistry()))
        ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario)
        result = execution.run(plan(config), ctx)
        assert result.status == "failed"
        assert result.metrics == {}
        assert store.get("step:001:evaluate")["status"] == "failed"
        assert not any(event["kind"] == "step" and event["details"]["step"] == "evaluate"
                       and event["details"]["status"] == "success" for event in store.events())


@pytest.mark.parametrize("field,value", [("round_id", "002"), ("kind", "probe"),
                                        ("protocol_id", "another-protocol")])
def test_cached_result_identity_is_checked(tmp_path, field, value):
    config = load_config(PROJECT / "configs/demo.yaml")
    with RunStore(tmp_path / "run") as store:
        execution = ExecutionModule(services(config, store), register_methods(MethodRegistry()))
        ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario)
        candidate = plan(config)
        result = execution.run(candidate, ctx)
        assert result.status == "success"
        raw = result.model_dump(mode="json")
        raw[field] = value
        store.set("result:exp-001", raw)
        with pytest.raises(ValueError, match="identity, kind or protocol"):
            execution.run(candidate, ctx)


@pytest.mark.parametrize("change", ["details", "proposal", "constraints"])
def test_reusing_experiment_id_with_changed_plan_is_rejected(tmp_path, change):
    config = load_config(PROJECT / "configs/demo.yaml")
    with RunStore(tmp_path / "run") as store:
        shared = services(config, store)
        execution = ExecutionModule(shared, register_methods(MethodRegistry()))
        ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario)
        candidate = plan(config, "probe-cache", kind="probe")
        result = execution.run(candidate, ctx)
        assert result.status == "success"
        changed = candidate.model_copy(deep=True)
        if change == "details":
            changed.details.changes["learning_rate"] = 0.16
        elif change == "proposal":
            changed.proposal.hypothesis = "A different research hypothesis"
        else:
            changed.constraints.append("A new experimental restriction")
        calls = len(shared.runner.requests)
        with pytest.raises(ValueError, match="ExperimentPlan changed"):
            execution.run(changed, ctx)
        assert len(shared.runner.requests) == calls
        assert store.get("result:probe-cache") == result.model_dump(mode="json")
