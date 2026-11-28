"""Verify the public workflow contracts independently of a recommendation task."""
import json
from dataclasses import replace
from typing import get_args, get_type_hints

import pytest
from pydantic import TypeAdapter, ValidationError

from openrse.methods import build_registry
from openrse.contracts import (AgentTaskResult, AppConfig, KnowledgeBundle, MethodsConfig,
                               ProposalBatch, ProposalSpec, ResearchContext, ScenarioSpec,
                               ScopeSpec, Selection)
from openrse.evolution import steps as evolution
from openrse.execution import steps as execution
from openrse.methods import MethodRegistry, MethodServices, StepInput
from openrse.proposal import steps as proposal
from openrse.proposal.interfaces import KnowledgeInput, ScopeInput, SelectInput
from openrse.store import RunStore


STEPS = {step.name: step for step in (
    proposal.ResolveScopeStep, proposal.RetrieveKnowledgeStep, proposal.GenerateProposalsStep,
    proposal.SelectProposalStep, proposal.BuildPlanStep, execution.AnalyzeRepositoryStep,
    execution.ImplementAndCheckStep, execution.RunTrainingStep, execution.EvaluateStep,
    execution.AnalyzeResultStep, evolution.SelectEvidenceStep, evolution.DistillExperienceStep,
    evolution.ApplyUpdateStep,
)}
REGISTRY = build_registry()
ATOMS = [(entry["step"], entry["method_id"]) for entry in REGISTRY.catalog() if entry["kind"] == "atomic"]


@pytest.mark.parametrize("step,method", ATOMS)
def test_each_builtin_implementation_matches_its_step_contract(step, method):
    assert set(STEPS) == set(MethodsConfig.model_fields)
    contract = STEPS[step]
    declared_input, declared_output = get_args(contract.__orig_bases__[0])
    hints = get_type_hints(REGISTRY.resolve(step, method).factory.__call__)
    assert hints["request"] is declared_input is contract.input_type
    assert issubclass(declared_input, StepInput)
    assert hints["return"] == declared_output
    assert TypeAdapter(declared_output).json_schema() == TypeAdapter(contract.output_type).json_schema()


@pytest.fixture
def step_context(tmp_path):
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=config.scenario)
    with RunStore(ctx.run_dir) as store:
        yield MethodServices(config=config, store=store, reasoner=None), ctx


@pytest.mark.parametrize("name", STEPS)
def test_each_step_rejects_a_foreign_request_before_side_effects(name, step_context):
    services, ctx = step_context
    bound = STEPS[name](services, REGISTRY)
    with pytest.raises(ValidationError):
        bound.run(StepInput(ctx))
    assert services.store.events() == []


def test_default_composition_revalidates_input_even_when_replaying(step_context):
    services, ctx = step_context
    bound = proposal.RetrieveKnowledgeStep(services, REGISTRY)
    request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
    completed = bound.run(request)
    assert isinstance(completed, KnowledgeBundle)
    assert bound.run(request) == completed
    events = services.store.events()
    for invalid in (ScopeInput(ctx), KnowledgeInput(ctx, KnowledgeBundle())):
        with pytest.raises(ValidationError):
            bound.run(invalid)
    assert services.store.events() == events


@pytest.mark.parametrize("bad_output", ["leaf", "combiner"])
def test_alias_and_composition_reject_wrong_output_before_success(bad_output, step_context):
    services, ctx = step_context
    registry = MethodRegistry()
    invalid = {"unrecognized_result": 1}

    def retrieve(request):
        return invalid if bad_output == "leaf" else KnowledgeBundle()

    registry.register("retrieve_knowledge", "source", lambda services: retrieve)
    registry.register_alias("retrieve_knowledge", "aliased_source", "source")
    combined = []

    def combine(request, outputs):
        combined.extend(outputs)
        return invalid

    registry.set_combiner("retrieve_knowledge", combine)
    services.config.methods.retrieve_knowledge = ["aliased_source"]
    bound = proposal.RetrieveKnowledgeStep(services, registry)
    with pytest.raises(ValidationError):
        bound.run(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))
    assert combined == ([] if bad_output == "leaf" else [KnowledgeBundle()])
    assert services.store.get("step:001:retrieve_knowledge")["status"] == "failed"


def test_structured_harness_choices_deliver_the_same_typed_packet(step_context):
    services, ctx = step_context
    candidate = ProposalSpec(proposal_id="p1", hypothesis="Test change", change_object="model",
                             expected_impact="Unmeasured", verification="Fixed validation")
    request = SelectInput(ctx, ProposalBatch(proposals=[candidate]), KnowledgeBundle())
    answer = Selection(proposal_id="p1", rationale="Only candidate")
    packets = []

    class Direct:
        def complete(self, task, payload, response_type):
            assert task == "select_proposal" and issubclass(response_type, Selection)
            assert response_type.model_json_schema()["properties"]["proposal_id"]["const"] == "p1"
            packets.append(payload)
            return answer

    class Runner:
        def run(self, task):
            assert task.role == "reasoner" and issubclass(task.response_type, Selection)
            assert task.context["schema"] == task.response_type.model_json_schema()
            packets.append(json.loads((task.workspace / "input.json").read_text(encoding="utf-8")))
            return AgentTaskResult(task_id=task.task_id, status="success",
                                   data={"result": answer.model_dump(mode="json")})

    services = replace(services, reasoner=Direct(), runner=Runner())
    for name in ("direct_llm", "mini_swe"):
        services.config.harnesses = {"select_proposal.model_estimate": name}
        bound = proposal.SelectProposalStep(services, REGISTRY)
        assert bound.run(request, scope_id=name) == answer
    assert len(packets) == 2 and packets[0] == packets[1]
