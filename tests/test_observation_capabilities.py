"""Exercise the common planning boundary and the actual declared task capabilities."""
from types import SimpleNamespace
import json
import sys

import pytest

from openrse.contracts import ObservationSpec, ParentRankingControl, PlanDetails, ScenarioSpec, ModelConfig
from openrse.execution.interfaces import observation_capabilities, validate_observations, InvalidObservationPlan
from openrse.proposal.interfaces import plan_response
from openrse.tasks import get_adapter


TASKS = ["tiger", "hstu", "onetrans", "intsr", "wukong", "rankmixer"]


def configured_adapter(scenario):
    """Supply inspect-established state for context-only tests without task data."""
    adapter = get_adapter(scenario.adapter)
    adapter.scenario, adapter.manifest = scenario, {}
    if scenario.adapter == "tiger":
        adapter.source_mode = scenario.source_mode == "source"
        adapter.mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
    return adapter


def observation(**changes):
    return ObservationSpec.model_validate(dict(name="forward", kind="intent", question="Does the new term participate?",
        criterion="The synthetic forward changes when the new term is enabled.", capability="cpu_intent",
        inputs=["candidate_source", "parent_source", "synthetic_inputs"], comparison="change",
        parent_behavior="Forward uses only the original term", candidate_behavior="Forward consumes the added term", **changes))


@pytest.mark.parametrize("task", TASKS)
def test_all_task_planners_reject_unavailable_inputs(tmp_path, task):
    scenario = ScenarioSpec(repository=tmp_path, adapter=task, source_mode="source")
    capabilities = observation_capabilities(get_adapter(task), scenario)
    plan = PlanDetails(implementation_task="Implement the new term", observations=[observation()])
    validate_observations(plan, capabilities)
    for inputs in (["validation_histories", "parent_predictions"], ["candidate_checkpoint"]):
        plan.observations[0] = observation().model_copy(update={"inputs": inputs})
        with pytest.raises(InvalidObservationPlan, match="inputs unavailable in before_training"):
            validate_observations(plan, capabilities)
    plan.observations[0] = ObservationSpec(name="groups", kind="segments", question="Group rows", criterion="Report metrics",
        capability="segments", inputs=["public_metadata", "aligned_predictions"], comparison="measurement")
    with pytest.raises(InvalidObservationPlan, match="Result Analyzer after formal scoring"):
        validate_observations(plan, capabilities)
    plan.observations[0].inputs.append("per_query_beam_provenance")
    validate_observations(plan, capabilities, require_binding=False)


@pytest.mark.parametrize("task", TASKS)
def test_task_configuration_uses_the_bound_planning_schema(tmp_path, task):
    from pathlib import Path
    from openrse.config import load_config
    from openrse.contracts import ResearchContext, ProposalSpec, ScopeSpec
    from openrse.proposal.interfaces import PlanInput
    from openrse.proposal.methods import requested_plan, observation_requirements
    from openrse.proposal.steps import BuildPlanStep
    root = Path(__file__).resolve().parents[1]
    config = load_config(next((root / "configs/tasks").glob(task + "_*.yaml")))
    adapter = configured_adapter(config.scenario)
    services = SimpleNamespace(config=config, adapter=adapter)
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=config.scenario)
    proposal = ProposalSpec(proposal_id="source", hypothesis="Use a new interaction term",
        change_object="candidate source", expected_impact="Unmeasured", verification="Measure forward participation")
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=config.scenario.task_id))
    items = []
    required = observation_requirements(services)["required_kinds"]
    assert "segments" not in required
    for kind in required:
        item = observation().model_copy(update={"name": kind, "kind": kind, "capability": "cpu_" + kind})
        items.append(item)
    draft = PlanDetails(implementation_task="Implement the new interaction", observations=items)
    checked = requested_plan(services, request).model_validate(draft.model_dump())
    BuildPlanStep.validate_result(SimpleNamespace(services=services), request, checked)
    from pydantic import ValidationError
    draft.observations.append(ObservationSpec(name="extra-groups", kind="segments", question="Custom slice",
        criterion="New subgroup statistics", capability="segments", inputs=["parent_predictions"], comparison="measurement"))
    with pytest.raises(ValidationError):
        requested_plan(services, request).model_validate(draft.model_dump())


@pytest.mark.parametrize("task", TASKS)
def test_source_review_receives_execution_checks_without_archived_segment_gates(tmp_path, monkeypatch, task):
    import openrse.execution.methods as methods
    from openrse.contracts import AgentTaskResult, AppConfig, ExperimentPlan, ProposalSpec
    from openrse.execution.interfaces import RepositoryInput
    scenario = ScenarioSpec(repository=tmp_path, adapter=task, source_mode="source")
    group = ObservationSpec(name="unsupported-group", kind="segments", required=True,
        question="Measure parent beam provenance", criterion="Report unavailable per-cell statistics")
    plan = ExperimentPlan(experiment_id="exp", round_id="002", protocol_id="fixed",
        proposal=ProposalSpec(proposal_id="p", hypothesis="Improve ranking", change_object="source",
                              expected_impact="Uncertain gain", verification="Fixed scorer"),
        details=PlanDetails(implementation_task="Change source", observations=[observation(), group]))
    before = plan.model_dump(mode="json")
    (tmp_path / "model.py").write_text("def forward(value):\n    return value\n", encoding="utf-8")
    seen = []
    def run(request):
        seen.append(request)
        return AgentTaskResult(task_id=request.task_id, status="success", data={
            "files": ["model.py"], "result": {"decision": "ready",
                "summary": "The source can implement the execution checks; archived subgroup gates are post-score diagnostics.",
                "evidence": ["model.py"], "blockers": [], "required_plan_changes": [], "blocking_evidence": []}})
    services = SimpleNamespace(config=AppConfig(scenario=scenario), adapter=configured_adapter(scenario),
                               runner=SimpleNamespace(run=run))
    ctx = SimpleNamespace(scenario=scenario, memories=[])
    monkeypatch.setattr(methods, "agent_limits", lambda *a, **k: {})
    monkeypatch.setattr(methods, "task_context", lambda *a: {})
    monkeypatch.setattr(methods, "execution_context", lambda services, request, context: context)
    result = methods.AnalyzeRepositoryMethod(services)(RepositoryInput(ctx, plan, tmp_path, tmp_path / "agent"))
    assert result.data["result"]["decision"] == "ready"
    assert seen[0].response_type.model_validate(result.data["result"]).blocking_evidence == []
    assert seen[0].context["plan"]["details"]["observations"] == [before["details"]["observations"][0]]
    assert plan.model_dump(mode="json") == before


def test_baseline_invariance_is_valid_but_cannot_claim_identical_change(tmp_path):
    capabilities = observation_capabilities(get_adapter("hstu"), ScenarioSpec(repository=tmp_path))
    item = observation().model_copy(update={"candidate_behavior": observation().parent_behavior})
    plan = PlanDetails(implementation_task="Preserve shape", observations=[item])
    with pytest.raises(InvalidObservationPlan, match="distinct source-grounded"):
        validate_observations(plan, capabilities)
    item.comparison = "invariance"
    validate_observations(plan, capabilities)


def test_native_rank_observations_require_structured_controls(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="tiger", source_mode="source")
    capabilities = observation_capabilities(get_adapter("tiger"), scenario)
    item = observation().model_copy(update={"kind": "mechanism", "capability": "ranking_change",
        "inputs": ["validation_histories", "parent_predictions"]})
    plan = PlanDetails(implementation_task="Rerank candidates", observations=[item])
    with pytest.raises(InvalidObservationPlan, match="declare parent_ranking_control"):
        validate_observations(plan, capabilities)
    plan.parent_ranking_control = ParentRankingControl(parameters={"mode": "parent"}, user_count=20)
    with pytest.raises(InvalidObservationPlan, match="min_changed_users"):
        validate_observations(plan, capabilities)
    plan.parent_ranking_control.min_changed_users = 5
    validate_observations(plan, capabilities)
    for task in TASKS[1:]:
        with pytest.raises(InvalidObservationPlan, match="declared observation capability"):
            validate_observations(plan, observation_capabilities(get_adapter(task), scenario))


@pytest.mark.parametrize("correct", [True, False])
def test_live_planner_corrects_binding_once_before_handoff(tmp_path, monkeypatch, correct):
    from openrse.runtime.budget import BudgetLedger
    from openrse.runtime.llm import JsonReasoner
    from openrse.store import RunStore
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu", source_mode="source")
    request = SimpleNamespace(ctx=SimpleNamespace(scenario=scenario), proposal=SimpleNamespace(action={}))
    schema = plan_response(request, [], observation_capabilities=observation_capabilities(get_adapter("hstu"), scenario))
    valid = PlanDetails(implementation_task="Implement the new term", observations=[observation()]).model_dump()
    invalid = json.loads(json.dumps(valid))
    invalid["observations"][0]["inputs"] = ["candidate_checkpoint"]
    calls = []
    def completion(**kwargs):
        calls.append(kwargs)
        payload = valid if correct and len(calls) == 2 else invalid
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))], usage=None)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion, completion_cost=lambda **kwargs: 0.0))
    monkeypatch.setenv("OBSERVATION_TEST_KEY", "test")
    with RunStore(tmp_path / "run") as store:
        ledger = BudgetLedger(store)
        reasoner = JsonReasoner(ModelConfig(backend="litellm", model_name="test", api_key_env="OBSERVATION_TEST_KEY"), ledger)
        if correct:
            result = reasoner.complete("build_plan", {}, schema)
            assert result.observations[0].inputs == valid["observations"][0]["inputs"]
        else:
            with pytest.raises(InvalidObservationPlan, match="before handoff after one correction"):
                reasoner.complete("build_plan", {}, schema)
        assert len(calls) == 2
        assert "before_training" in calls[1]["messages"][-1]["content"]
        assert store.get("round:001:active_plan") is None
