"""Source parameter actions and legacy change dictionaries keep separate semantics."""
from types import SimpleNamespace
from dataclasses import replace

import pytest
from pydantic import ValidationError

from openrse.methods import build_registry
from openrse.contracts import ExecutionSpec, KnowledgeBundle, PlanDetails, ProposalBatch, ScopeSpec, Selection
from openrse.proposal.flow import ProposalModule
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.interfaces import plan_response, proposal_response
from test_source_research_methods import candidate, source_case


def parameter_case(source_case):
    services, ctx, _ = source_case
    proposal = candidate("dropout").model_copy(update={"action": {"parameters": {"dropout": .1}}})
    details = PlanDetails(implementation_task="Apply dropout through the existing launcher",
        changes={"description": "Use the declared runtime parameter; no source edit needed"},
        execution=ExecutionSpec(parameters={"dropout": .1}))
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=ctx.scenario.task_id))
    return services, ctx, request, details


def test_typed_parameter_action_accepts_independent_change_description(source_case):
    _, _, request, details = parameter_case(source_case)
    assert plan_response(request, []).model_validate(details.model_dump()).execution.parameters == {"dropout": .1}


def test_parameter_alias_is_canonical_before_selection_and_plan(source_case):
    _, _, request, details = parameter_case(source_case)
    request.proposal.action = {"execution_parameters": {"dropout": .1}}
    response = proposal_response(1, source=True)
    batch = response.model_validate({"proposals": [request.proposal]})
    request = replace(request, proposal=batch.proposals[0])
    assert request.proposal.action == {"parameters": {"dropout": .1}}
    assert plan_response(request, []).model_validate(details.model_dump()).execution.parameters == {"dropout": .1}
    details.execution.parameters = {"dropout": .2}
    with pytest.raises(ValidationError, match="selected action.parameters"):
        plan_response(request, []).model_validate(details.model_dump())


@pytest.mark.parametrize("action", [
    {"execution_parameters": .1},
    {"execution_parameters": {"dropout": .1}, "parameters": .1},
    {"execution_parameters": {"dropout": .1}, "parameters": {"dropout": .2}},
    {"execution_parameters": {"enabled": True}, "parameters": {"enabled": 1}},
])
def test_parameter_alias_cannot_hide_conflicting_settings(source_case, action):
    _, _, request, _ = parameter_case(source_case)
    request.proposal.action = action
    with pytest.raises(ValidationError, match="aliases must agree"):
        proposal_response(1, source=True).model_validate({"proposals": [request.proposal]})


def test_parameter_alias_does_not_reinterpret_legacy_actions(source_case):
    _, _, request, _ = parameter_case(source_case)
    request.proposal.action = {"execution_parameters": {"dropout": .1}}
    batch = proposal_response(1).model_validate({"proposals": [request.proposal]})
    assert batch.proposals[0].action == request.proposal.action


def test_parameter_alias_does_not_create_a_distinct_candidate(source_case):
    _, _, request, _ = parameter_case(source_case)
    alias = request.proposal.model_copy(update={"proposal_id": "alias",
        "action": {"execution_parameters": {"dropout": .1}}})
    with pytest.raises(ValidationError, match="distinct candidates"):
        proposal_response(2, source=True).model_validate({"proposals": [request.proposal, alias]})


def test_parameter_action_matches_equivalent_declared_cli_spelling(source_case):
    _, _, request, details = parameter_case(source_case)
    request.proposal.action = {"parameters": {"learning_rate": .002}}
    details.execution = ExecutionSpec(parameters={"--learning-rate": .002})
    assert plan_response(request, []).model_validate(details.model_dump()).execution.parameters == {"--learning-rate": .002}


@pytest.mark.parametrize("parameters", [{}, {"dropout": .2}, {"dropout": True}])
def test_parameter_action_still_rejects_missing_or_changed_execution(source_case, parameters):
    _, _, request, details = parameter_case(source_case)
    details.execution = ExecutionSpec(parameters=parameters)
    with pytest.raises(ValidationError, match="selected action.parameters"):
        plan_response(request, []).model_validate(details.model_dump())


def test_source_flow_never_overwrites_description_with_legacy_action(source_case):
    services, ctx, request, details = parameter_case(source_case)
    module = ProposalModule(services, build_registry())
    module.resolve_scope = SimpleNamespace(run=lambda _: request.scope)
    module.retrieve_knowledge = SimpleNamespace(run=lambda _: KnowledgeBundle())
    module.generate_proposals = SimpleNamespace(run=lambda _: ProposalBatch(proposals=[request.proposal]))
    module.select_proposal = SimpleNamespace(run=lambda _: Selection(proposal_id=request.proposal.proposal_id,
                                                                     rationale="Parameter intervention"))
    module.build_plan = SimpleNamespace(run=lambda _: details)
    plan = module.run(ctx)
    assert plan.details.changes == details.changes
    assert plan.details.execution.parameters == {"dropout": .1}


def test_formal_handoff_uses_one_cli_alias_rule_and_preserves_measured_mapping(source_case):
    from openrse.proposal.methods import bind_selected_execution
    services, ctx, _ = source_case
    proposal = candidate("rate").model_copy(update={"action": {"parameters": {"learning_rate": .002}}})
    chosen = {"parameters": {"learning-rate": .002}, "entrypoint": None, "initialization": "fresh"}
    selection = Selection(proposal_id=proposal.proposal_id, rationale="Measured candidate",
                          probe_evidence={"proposal_id": proposal.proposal_id, "execution": chosen})
    request = PlanInput(ctx, proposal, ScopeSpec(task_id=ctx.scenario.task_id), selection=selection)
    response = plan_response(request, [], execution_capabilities={"parameters": {"encoding": "scalar_cli"}})
    details = response(implementation_task="Keep the measured source", execution={"parameters": {"learning_rate": .002}})
    bound = bind_selected_execution(request, details)
    assert bound.execution.parameters == chosen["parameters"]
    ctx.scenario.execution.parameters = {"learning_rate": .001}
    inherited = response(implementation_task="Inherit the measured intervention")
    assert inherited.execution.parameters == chosen["parameters"]
    for invalid in ({"learning_rate": .003}, {"learning_rate": .002, "learning-rate": .002}):
        with pytest.raises(ValidationError):
            response(implementation_task="Wrong intervention", execution={"parameters": invalid})


def test_configuration_keys_do_not_inherit_cli_alias_equivalence(source_case):
    from openrse.proposal.interfaces import equivalent_parameters
    assert equivalent_parameters({"learning_rate": .002}, {"learning-rate": .002})
    assert not equivalent_parameters({"learning_rate": .002}, {"learning-rate": .002}, encoding="config_yaml")
    assert not equivalent_parameters({"flag": True}, {"flag": 1})
