"""Screening purpose reaches every planner and harness before a plan is frozen."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openrse.contracts import (ExecutionSpec, ExperimentPlan, KnowledgeBundle, ObservationSpec,
                              PlanDetails, ScopeSpec, Selection)
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.methods import (ProbeScreeningSelector, TrainingPlanBuilder, requested_plan,
                                     planning_execution_context)
from openrse.proposal.interfaces import complete
from openrse.runtime.research_context import experiment_context
from openrse.runtime.harnesses import EvidenceReasoner, MiniReasoner
from openrse.runtime.llm import schema_feedback
from openrse.tasks.autorse.execution import resolve_execution_spec
from test_source_research_methods import candidate, source_case
from test_probe_handoff import probe_request
from test_reasoning_evidence import Answer, case


def resolved_services(services):
    return replace(services, adapter=SimpleNamespace(
        resolve_execution_spec=resolve_execution_spec,
        execution_capabilities=lambda scenario: {"parameters": {"encoding": "scalar_cli"}}))


def test_planner_sees_effective_twenty_step_probe_before_model_call(source_case):
    services, ctx, reasoner = source_case
    ctx.scenario.probe_execution = ExecutionSpec()
    services = resolved_services(services)
    request = PlanInput(ctx, candidate("dropout"), ScopeSpec(task_id=ctx.scenario.task_id), kind="probe")
    TrainingPlanBuilder(services)(request)
    payload = reasoner.calls[-1][1]
    purpose = payload["experiment_purpose"]
    assert purpose["kind"] == "probe"
    assert payload["execution_budget"]["max_optimizer_steps"] == 20
    assert purpose["comparison"]["reference"] == "same_budget_candidates"
    assert purpose["comparison"]["parent_formal_metric_role"] == "context_only"
    assert purpose["comparison"]["requires_metric_gain"] is False
    assert purpose["formal_execution"]["max_optimizer_steps"] is None
    assert not (ctx.run_dir / "artifacts/execution.json").exists()


def test_probe_scope_survives_plan_handoff_and_formal_uses_independent_budget(source_case):
    services, ctx, reasoner = source_case
    services = resolved_services(services)
    seen = []

    def run(plan, context):
        seen.append(plan)
        return ctx.champion.model_copy(update={"metrics": {"mse": .5}})

    ProbeScreeningSelector(replace(services, run_experiment=run))(probe_request(ctx))
    assert seen and all(plan.kind == "probe" for plan in seen)
    assert all(any("screening probe" in value for value in plan.constraints) for plan in seen)
    assert all(value in seen[0].constraints for value in ctx.scenario.constraints)
    assert reasoner.calls[0][1]["experiment_purpose"]["kind"] == "probe"
    assert reasoner.calls[0][1]["experiment_purpose"]["formal_execution"]["max_optimizer_steps"] is None
    assert reasoner.calls[0][1]["execution_budget"]["max_optimizer_steps"] == 7
    formal = experiment_context(services, ctx, "formal")
    assert formal["effective_execution"]["max_optimizer_steps"] is None


def test_probe_budget_violation_is_corrected_before_handoff(source_case):
    services, ctx, _ = source_case
    ctx.scenario.probe_execution = ExecutionSpec()
    request = PlanInput(ctx, candidate("dropout"), ScopeSpec(task_id=ctx.scenario.task_id), kind="probe")
    response = requested_plan(resolved_services(services), request)
    with pytest.raises(ValidationError):
        response(implementation_task="An incorrectly full training", execution={"max_optimizer_steps": 670})
    assert response(implementation_task="Run the actual short probe").execution.max_optimizer_steps is None


def test_default_permissions_and_fixed_population_match_the_adapter(source_case):
    services, ctx, _ = source_case
    ctx.scenario.editable_paths = []
    ctx.scenario.execution.training_user_limit = 32
    adapter = SimpleNamespace(resolve_execution_spec=resolve_execution_spec,
        agent_context=lambda scenario: {"editable": ["model/*.py"], "protected": ["score.py"]})
    purpose = experiment_context(replace(services, adapter=adapter), ctx, "probe")
    permissions = purpose["hard_constraints"]["task.permissions"]["value"]
    assert permissions["editable"] == ["model/*.py"] and permissions["protected"] == ["score.py"]
    assert purpose["hard_constraints"]["execution.training_user_limit"]["rule"] == "fixed"


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
def test_both_harnesses_keep_current_probe_and_observed_candidate_facts(tmp_path, harness):
    services, request, seen, _, candidate_source = case(tmp_path)
    services.adapter = SimpleNamespace(resolve_execution_spec=resolve_execution_spec)
    request.kind = "probe"
    request.plan = SimpleNamespace(kind="probe", experiment_id="probe-001-0",
        details=SimpleNamespace(execution=ExecutionSpec(parameters={"dropout": .05}), observations=[]))
    captured = []

    class Capture:
        def complete(self, task, payload, response_type):
            captured.append(payload)
            return response_type(value=7)

    services.reasoner = Capture()
    if harness == "direct_llm":
        EvidenceReasoner(services, request).complete("build_plan", {}, Answer)
        facts = captured[0]["research_context"]
    else:
        MiniReasoner(services, request, "training_plan").complete("build_plan", {}, Answer)
        facts = json.loads((seen[0].workspace / "input.json").read_text())["research_context"]
    assert facts["experiment_purpose"]["kind"] == "probe"
    assert facts["experiment_purpose"]["effective_execution"]["max_optimizer_steps"] == 20
    execution = facts["research_execution"]
    assert execution["candidate_execution"]["parameters"] == {"dropout": .05}
    assert execution["observed_execution"]["candidate"]["training"]["steps"] == 2


def test_formal_response_inherits_frozen_observations_without_generating_them(source_case):
    services, ctx, _ = source_case
    proposal = candidate("dropout")
    observation = ObservationSpec(name="dropout-active", kind="mechanism", question="Does dropout participate?",
                                  criterion="Consecutive evaluation-mode calls are deterministic", capability="cpu_mechanism",
                                  comparison="invariance", inputs=["candidate_source", "candidate_checkpoint", "synthetic_inputs"])
    probe = ExperimentPlan(experiment_id="probe-001-0", round_id="001", kind="probe",
        protocol_id=ctx.scenario.protocol_id, proposal=proposal,
        details=PlanDetails(implementation_task="Measured implementation", observations=[observation]))
    services.store.put_once("execution_plan:" + probe.experiment_id, probe.model_dump(mode="json"))
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=ctx.scenario.task_id), selection=Selection(
        proposal_id=proposal.proposal_id, rationale="Measured source", probe_experiment_id=probe.experiment_id))
    response = requested_plan(services, request)
    inherited = response(implementation_task="Independent formal training")
    assert inherited.observations == [observation]
    # A custom harness returning a BaseModel must preserve omitted/default fields.
    reasoner = SimpleNamespace(complete=lambda *args: PlanDetails(implementation_task="Formal training"))
    assert complete(reasoner, "build_plan", {}, response, PlanDetails).observations == [observation]
    for supplied in ([], [observation.model_copy(update={"criterion": "Changed assertion"}).model_dump()]):
        with pytest.raises(ValidationError) as error:
            response(implementation_task="Formal training", observations=supplied)
        feedback = schema_feedback(error.value)
        assert feedback["schema_error_type"] == "selected_probe_observation_mismatch"
        assert "Omit observations" in feedback["correction"]


def test_action_mismatch_feedback_explains_the_binding_rule(source_case):
    services, ctx, _ = source_case
    proposal = candidate("rate").model_copy(update={"action": {"parameters": {"learning_rate": .002}}})
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=ctx.scenario.task_id))
    with pytest.raises(ValidationError) as error:
        requested_plan(services, request)(implementation_task="Use another rate",
                                        execution={"parameters": {"learning_rate": .003}})
    feedback = schema_feedback(error.value)
    assert feedback["schema_error_type"] == "selected_action_mismatch"
    assert "execution.parameters" in feedback["correction"]
