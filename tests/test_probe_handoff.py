"""Probe isolation and measured-intervention handoff to the formal planner."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openrse.contracts import (ExecutionAttempt, ExecutionSpec, ExperimentPlan, KnowledgeBundle, ObservationSpec,
                               PlanDetails, ProposalBatch, ResearchFeedback, ResultAnalysis, ScopeSpec, Selection)
from openrse.execution.interfaces import InvalidObservationPlan
from openrse.proposal.flow import ProposalModule
from openrse.proposal.interfaces import PlanInput, SelectInput
from openrse.proposal.methods import ProbeScreeningSelector, TrainingPlanBuilder
from openrse.proposal.methods import finish_plan
from openrse.proposal.interfaces import plan_response
from openrse.methods import build_registry
from openrse.runtime.budget import BudgetExceeded
from test_source_research_methods import candidate, source_case


def probe_request(ctx):
    return SelectInput(ctx, ProposalBatch(proposals=[candidate("broken"), candidate("working")]), KnowledgeBundle())


def test_invalid_probe_plan_preserves_failure_and_tries_other_candidate(source_case):
    services, ctx, reasoner = source_case
    original = reasoner.complete
    attempts = []

    def complete(task, payload, response_type):
        if payload.get("proposal", {}).get("proposal_id") == "broken":
            attempts.append("broken")
            raise InvalidObservationPlan("The requested observation cannot run")
        return original(task, payload, response_type)

    reasoner.complete = complete
    measured = []

    def run(plan, context):
        measured.append(plan.experiment_id)
        assert plan.details.execution.max_optimizer_steps == 7
        result = ctx.champion.model_copy(update={"experiment_id": plan.experiment_id, "kind": "probe",
            "metrics": {"mse": 0.5}, "code_version": "candidate-v1"})
        services.store.put_once("result:" + plan.experiment_id, result.model_dump(mode="json"))
        return result

    selector = ProbeScreeningSelector(replace(services, run_experiment=run))
    selected = selector(probe_request(ctx))
    assert selected.proposal_id == "working" and measured == ["probe-001-1"]
    failed = services.store.get("result:probe-001-0")
    assert failed["stage"] == "build_plan" and failed["kind"] == "probe" and not failed["metrics"]
    assert services.store.get("execution_plan:probe-001-0")["proposal"]["proposal_id"] == "broken"
    assert selected.probe_evidence["execution"]["parameters"] == {"learning_rate": 0.003}
    assert selected.probe_evidence["metrics"] == {"mse": 0.5}
    selector(probe_request(ctx))
    assert attempts == ["broken"], "An interrupted selector must reuse the persisted planning failure"


def test_auxiliary_observation_failure_keeps_valid_probe_score(source_case):
    services, ctx, _ = source_case
    ctx.scenario.direction = "min"

    def run(plan, context):
        score = 0.1 if plan.proposal.proposal_id == "broken" else 0.5
        analysis = ResultAnalysis(summary="Valid measurement with an unavailable mechanism observer", feedback=[
            ResearchFeedback(kind="mechanism", summary="Checker could not execute", values={"status": "checker_error"})])
        return ctx.champion.model_copy(update={"metrics": {"mse": score}, "analysis": analysis,
            "attempts": [ExecutionAttempt(number=1, stage="evaluate", outcome="measured",
                code_version="test", workspace=ctx.scenario.repository, evidence={
                    "training": {"mechanism_checks": [{"values": {"status": "error"}}]},
                    "observation_issues": {"dropout": "Invalid reseeding criterion"}})]})

    selection = ProbeScreeningSelector(replace(services, run_experiment=run))(probe_request(ctx))
    assert selection.proposal_id == "broken"
    assert selection.probe_evidence["observations"][0]["values"]["status"] == "checker_error"
    assert selection.probe_evidence["mechanism_checks"][0]["values"]["status"] == "error"
    assert selection.probe_evidence["observation_issues"]["dropout"] == "Invalid reseeding criterion"


def test_probe_budget_stop_never_becomes_all_candidates_failed(source_case):
    services, ctx, _ = source_case

    def run(plan, context):
        raise BudgetExceeded("Budget ended", scope="task")

    with pytest.raises(BudgetExceeded):
        ProbeScreeningSelector(replace(services, run_experiment=run))(probe_request(ctx))


def test_formal_planner_receives_probe_evidence_and_keeps_research_parameters(source_case):
    services, ctx, reasoner = source_case
    ctx.scenario.direction = "min"
    ctx.scenario.execution = ExecutionSpec(max_epochs=5)

    def run(plan, context):
        services.store.put_once("execution_plan:" + plan.experiment_id, plan.model_dump(mode="json"))
        return ctx.champion.model_copy(update={"metrics": {"mse": 0.1 if plan.proposal.proposal_id == "working" else 0.5}})

    shared = replace(services, run_experiment=run)
    module = ProposalModule(shared, build_registry())
    scope = ScopeSpec(task_id=ctx.scenario.task_id, constraints=ctx.scenario.constraints)
    module.resolve_scope = SimpleNamespace(run=lambda request: scope)
    module.retrieve_knowledge = SimpleNamespace(run=lambda request: KnowledgeBundle())
    module.generate_proposals = SimpleNamespace(run=lambda request: probe_request(ctx).proposals)
    module.select_proposal = SimpleNamespace(run=ProbeScreeningSelector(shared))
    plan = module.run(ctx)
    assert plan.proposal.proposal_id == "working" and plan.kind == "formal"
    assert plan.details.execution.parameters == {"learning_rate": 0.003}
    assert plan.details.execution.max_epochs == 5
    assert plan.details.execution.max_optimizer_steps is None
    final_payload = reasoner.calls[-1][1]
    assert final_payload["selected_probe"]["experiment_id"] == "probe-001-1"
    assert final_payload["selected_probe"]["metrics"] == {"mse": 0.1}
    request = PlanInput(ctx, plan.proposal, scope, selection=module.select_proposal.run(probe_request(ctx)))
    response = plan_response(request, [])
    with pytest.raises(ValidationError, match="selected probe research parameters"):
        response(implementation_task="Unapproved new rate", execution={"parameters": {"learning_rate": 0.9}})


def test_parameter_capability_contract_reaches_training_planner(source_case):
    services, ctx, reasoner = source_case
    adapter = SimpleNamespace(execution_capabilities=lambda scenario: {"parameters": {"encoding": "scalar_cli"}})
    TrainingPlanBuilder(replace(services, adapter=adapter))(
        PlanInput(ctx, candidate("regularization"), ScopeSpec(task_id=ctx.scenario.task_id)))
    payload = reasoner.calls[-1][1]
    assert payload["execution_capabilities"]["parameters"]["encoding"] == "scalar_cli"
    assert "parameter-only" in payload["execution_instructions"]


def test_selected_probe_records_inherited_effective_initialization(source_case):
    from openrse.runtime.research_context import execution_evidence
    services, ctx, _ = source_case
    ctx.scenario.execution = ExecutionSpec(initialization="pretrained")
    actual = []

    def run(plan, context):
        actual.append(execution_evidence(services, context, plan)["candidate_execution"])
        return ctx.champion.model_copy(update={"metrics": {"mse": 0.5}})

    selection = ProbeScreeningSelector(replace(services, run_experiment=run))(probe_request(ctx))
    assert all(value["initialization"] == "pretrained" for value in actual)
    assert selection.probe_evidence["execution"] == actual[0]


@pytest.mark.parametrize("mode", ["implementation", "hypothesis"])
def test_formal_plan_reuses_frozen_probe_questions_only_in_implementation_mode(source_case, mode):
    services, ctx, _ = source_case
    services.config.probe_selection = mode
    proposal = candidate("regularization")
    original = ObservationSpec(name="probe-question", kind="intent", question="Is dropout applied?",
                               criterion="The actual forward path applies dropout once")
    new = original.model_copy(update={"name": "different-question", "criterion": "An unrelated new assertion"})
    probe = ExperimentPlan(kind="probe", experiment_id="probe-001-0", round_id="001",
        protocol_id=ctx.scenario.protocol_id, proposal=proposal,
        details=PlanDetails(implementation_task="Measured source", observations=[original],
                            execution=ExecutionSpec(max_optimizer_steps=7)))
    services.store.put_once("execution_plan:probe-001-0", probe.model_dump(mode="json"))
    selection = Selection(proposal_id=proposal.proposal_id, rationale="Measured result",
        probe_experiment_id=probe.experiment_id)
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=ctx.scenario.task_id), selection=selection)
    details = finish_plan(services, request, PlanDetails(implementation_task="New proposed instructions", observations=[new]))
    assert details.observations == ([original] if mode == "implementation" else [new])
    assert details.execution.max_optimizer_steps is None, "Formal training must not inherit the short probe limit"
