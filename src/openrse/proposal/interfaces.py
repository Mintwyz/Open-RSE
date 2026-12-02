"""Proposal step inputs and request-bound model response contracts."""

from dataclasses import dataclass, field
from typing import Literal
from openrse.contracts import (KnowledgeBundle,
    ProposalBatch,
    ProposalSpec,
    ScopeSpec,
    Selection,
    Contract,
    ExecutionSpec,
    ObservationSpec,
    PlanDetails)
from openrse.methods import StepInput
import json
from pydantic import Field, ValidationError, create_model, model_validator
from pydantic_core import PydanticCustomError


@dataclass(frozen=True)
class ScopeInput(StepInput):
    pass


@dataclass(frozen=True)
class KnowledgeInput(StepInput):
    scope: ScopeSpec


@dataclass(frozen=True)
class GenerateInput(StepInput):
    scope: ScopeSpec
    knowledge: KnowledgeBundle
    count: int


@dataclass(frozen=True)
class SelectInput(StepInput):
    proposals: ProposalBatch
    knowledge: KnowledgeBundle


@dataclass(frozen=True)
class PlanInput(StepInput):
    proposal: ProposalSpec
    scope: ScopeSpec
    knowledge: KnowledgeBundle = field(default_factory=KnowledgeBundle)
    selection: Selection | None = None
    kind: Literal["probe", "formal"] = "formal"


def complete(reasoner, task, payload, response_type, output_type):
    result = reasoner.complete(task, payload, response_type)
    # Custom harnesses also cross the same boundary; public step output types stay stable.
    checked = response_type.model_validate(result.model_dump(exclude_unset=True) if hasattr(result, "model_dump") else result)
    return output_type.model_validate(checked.model_dump())


def proposal_key(proposal):
    return json.dumps({"hypothesis": " ".join(proposal.hypothesis.lower().split()),
                       "change_object": proposal.change_object, "action": proposal.action}, sort_keys=True)


def proposal_response(count, *, source=False, exact=True, excluded=()):
    """Exact batches and open search pools have deliberately different size contracts."""
    fields = {"proposal_id": (str, Field(min_length=1, pattern=r"\S"))}
    if source:
        fields.update({name: (str, Field(min_length=1, pattern=r"\S"))
                       for name in ("hypothesis", "change_object", "verification")})
        fields["action"] = (dict, Field(default_factory=dict, description=(
            "For runtime parameter changes use {\"parameters\": {\"parameter_name\": value}}. "
            "The plan must preserve these values in execution.parameters. Use {} for source edits.")))
    candidate = create_model("ResearchCandidate", __base__=ProposalSpec, **fields)
    forbidden = set(excluded)

    @model_validator(mode="before")
    @classmethod
    def unpack_candidates(cls, value):
        if isinstance(value, dict) and isinstance(value.get("proposals"), list):
            proposals = []
            for raw in value["proposals"]:
                proposal = raw.model_dump() if isinstance(raw, ProposalSpec) else raw
                action = proposal.get("action") if isinstance(proposal, dict) else None
                if source and isinstance(action, dict) and "execution_parameters" in action:
                    parameters = action["execution_parameters"]
                    if not isinstance(parameters, dict) or ("parameters" in action and
                            (not isinstance(action["parameters"], dict) or not equivalent_parameters(
                                action["parameters"], parameters, encoding="config_yaml"))):
                        raise PydanticCustomError("ambiguous_parameter_action",
                            "Use one action.parameters mapping; parameter aliases must agree")
                    # Normalize before selection and identity hashing so every
                    # downstream method sees the same executable intervention.
                    action = {key: item for key, item in action.items() if key != "execution_parameters"}
                    proposal = {**proposal, "action": {**action, "parameters": parameters}}
                proposals.append(proposal)
            return {**value, "proposals": proposals}
        return value

    @model_validator(mode="after")
    def validate_candidates(self):
        ids = [proposal.proposal_id for proposal in self.proposals]
        if len(ids) != len(set(ids)):
            raise PydanticCustomError("duplicate_proposal_ids", "Proposal IDs must be unique")
        keys = [proposal_key(proposal) for proposal in self.proposals]
        if source and len(set(keys)) < count:
            raise PydanticCustomError("duplicate_candidates", "At least {count} distinct candidates are required", {"count": count})
        if forbidden.intersection(keys):
            raise PydanticCustomError("unchanged_generation_seed", "Generate new candidates; do not reorder or return unchanged seeds")
        return self

    return create_model("RequestedProposalBatch", __base__=ProposalBatch,
        __validators__={"unpack_candidates": unpack_candidates, "validate_candidates": validate_candidates},
        proposals=(list[candidate], Field(min_length=count, max_length=count if exact else None,
            description=f"Exactly {count} candidates." if exact else f"At least {count} distinct candidates; a larger search pool is allowed.")))


def selection_response(proposals):
    """Model estimates choose proposals; execution references come from programs."""
    ids = tuple(proposal.proposal_id for proposal in proposals)
    return create_model("RequestedSelection", __base__=Contract,
        proposal_id=(Literal[ids], Field(description="Choose one of these generated proposal IDs.")),
        rationale=(str, Field(description="Explain the choice using supplied evidence. References in prose do not claim an executed proposal.")))


def equivalent_parameters(left, right, *, encoding="scalar_cli"):
    """Compare effective CLI names without changing the selected probe's stored mapping."""
    def canonical(values):
        result = {}
        for key, value in values.items():
            name = key.removeprefix("--").replace("_", "-") if encoding == "scalar_cli" else key
            if name in result:
                return None
            result[name] = value
        return result
    a, b = canonical(left), canonical(right)
    return (a is not None and b is not None and a == b
            and all(isinstance(a[key], bool) == isinstance(b[key], bool) for key in a))


def selected_source_action_matches(proposal, details, defaults=None):
    """Parameter interventions bind executed settings, not the prose change description."""
    action = proposal.action
    if isinstance(action.get("parameters"), dict):
        normalize = lambda values: {key.removeprefix("--").replace("_", "-"): value
                                    for key, value in values.items()}
        expected = normalize(action["parameters"])
        if len(expected) != len(action["parameters"]):
            return False
        actual = normalize({**(defaults or {}), **details.execution.parameters})
        return all(key in actual and actual[key] == value
                   and isinstance(actual[key], bool) == isinstance(value, bool) for key, value in expected.items())
    return not (action and details.changes and details.changes != action)


def plan_response(request, required_kinds, *, parent_control_supported=False,
                  execution_capabilities=None, parameter_validator=None, observation_capabilities=None,
                  required_rule_observations=None, execution_controls=None, execution_validator=None,
                  frozen_observations=None, frozen_execution_controls=None):
    source = request.ctx.scenario.source_mode == "source"
    selection = getattr(request, "selection", None)
    selected = selection.probe_evidence if selection else {}
    required = set(required_kinds) if source else set()
    fields = {"implementation_task": (str, Field(min_length=1, pattern=r"\S"))}
    if not parent_control_supported:
        fields["parent_ranking_control"] = (None, None)
    if source:
        controls = execution_controls if execution_controls is not None else request.ctx.scenario.execution.model_dump(exclude_none=True)
        execution_fields = {}
        if execution_capabilities:
            execution_fields["parameters"] = (dict[str, object], Field(default_factory=dict,
                description=json.dumps(execution_capabilities["parameters"], sort_keys=True)))
        if selected:
            inherited = selected["execution"].get("parameters", {})
            execution_fields["parameters"] = (dict[str, object], Field(
                default_factory=lambda: dict(inherited),
                description="Already measured probe parameters. Omit to inherit; if supplied retain the selected effective values."))
        for name in ("max_optimizer_steps", "max_epochs", "max_evaluation_users", "timeout_seconds"):
            if controls.get(name) is not None:
                execution_fields[name] = (int | None, Field(default=None, gt=0, le=controls[name]))
        for name in ("training_user_limit", "initialization"):
            if controls.get(name) is not None:
                execution_fields[name] = (Literal[controls[name]] | None,
                    Field(default=None, description="Fixed task control; omit to inherit. Do not change it."))
        for name, value in (frozen_execution_controls or {}).items():
            execution_fields[name] = (None, None) if value is None else (
                Literal[value] | None, Field(default=None, description="Shared comparison control; omit to inherit, or preserve exactly."))
        execution = create_model("BoundedExecution", __base__=ExecutionSpec, **execution_fields)
        fields["execution"] = (execution, Field(default_factory=execution))
        observation_type = ObservationSpec
        if observation_capabilities is not None:
            observation_type = create_model("BoundObservation", __base__=ObservationSpec,
                kind=(Literal["intent", "mechanism"], Field(description="Execution check; segment analysis runs after scoring")),
                capability=(Literal[tuple(observation_capabilities)], Field(description="Executor and phase from the supplied capability table")),
                inputs=(list[str], Field(min_length=1)),
                comparison=(Literal["invariance", "change", "measurement"], ...))
        fields["observations"] = (list[observation_type], Field(default_factory=list, min_length=len(required),
            description="Unique names. Required observation kinds: " + ", ".join(sorted(required))
                + ". Required rule observations by name and question: " + json.dumps(required_rule_observations or {}),
            json_schema_extra={"allOf": [{"contains": {"type": "object", "properties": {
                "kind": {"const": kind}, "required": {"const": True}}, "required": ["kind"]},
                "minContains": 1} for kind in sorted(required)]} if required else None))

    frozen = None if frozen_observations is None else [ObservationSpec.model_validate(o) for o in frozen_observations]
    if frozen is not None:
        fields["observations"] = (list[ObservationSpec], Field(
            default_factory=lambda: [item.model_copy(deep=True) for item in frozen],
            description="Already frozen by the selected measured probe. Omit to inherit; if supplied, preserve the exact observations."))

    @model_validator(mode="after")
    def validate_plan(self):
        if frozen is not None and self.observations != frozen:
            raise PydanticCustomError("selected_probe_observation_mismatch",
                "Omit observations to inherit the selected probe's frozen observations, or copy them exactly. Do not regenerate criteria.")
        names = [observation.name for observation in self.observations]
        if len(names) != len(set(names)):
            raise PydanticCustomError("duplicate_observation_names", "Frozen observation names must be unique")
        actual = {observation.kind for observation in self.observations if observation.required}
        missing_rules = set(required_rule_observations or {}) - {o.name for o in self.observations if o.required}
        if source and missing_rules:
            raise PydanticCustomError("observation_contract", "Bind the required rule observations: " + ", ".join(sorted(missing_rules)))
        if required - actual:
            raise PydanticCustomError("missing_observations", "Source plan lacks required frozen observations: {kinds}",
                                     {"kinds": ", ".join(sorted(required - actual))})
        if source and observation_capabilities is not None:
            from openrse.execution.interfaces import InvalidObservationPlan, validate_observations
            try:
                validate_observations(self, observation_capabilities)
            except InvalidObservationPlan as exc:
                raise PydanticCustomError("observation_contract", str(exc)) from exc
        if source and not selected_source_action_matches(request.proposal, self, request.ctx.scenario.execution.parameters):
            raise PydanticCustomError("selected_action_mismatch", "Preserve selected action.parameters in execution.parameters; "
                "other source actions must retain their declared changes")
        selection = getattr(request, "selection", None)
        selected = selection.probe_evidence if selection else {}
        if source and selected:
            chosen = selected["execution"]
            if self.execution.parameters and not equivalent_parameters(self.execution.parameters, chosen.get("parameters", {}),
                    encoding=(execution_capabilities or {}).get("parameters", {}).get("encoding", "scalar_cli")):
                raise PydanticCustomError("selected_probe_mismatch", "Retain the selected probe research parameters from selected_probe.execution")
            if self.execution.entrypoint is not None and self.execution.entrypoint != chosen.get("entrypoint"):
                raise PydanticCustomError("selected_probe_mismatch", "Retain the selected probe entrypoint from selected_probe.execution")
        if source and execution_validator is not None:
            try:
                execution_validator(self.execution)
            except ValueError as exc:
                raise PydanticCustomError("execution_contract", "{reason}", {"reason": str(exc)}) from exc
        if source and parameter_validator is not None:
            parameters = (selected["execution"].get("parameters", {}) if selected else
                          {**request.ctx.scenario.execution.parameters, **self.execution.parameters})
            try:
                parameter_validator(parameters, entrypoint=self.execution.entrypoint)
            except ValueError as exc:
                if getattr(exc, "parameter", None) is not None and getattr(exc, "code", None):
                    raise ValidationError.from_exception_data("ExecutionParameters", [{
                        "type": PydanticCustomError(exc.code, "Invalid execution parameter; follow the supplied encoding/protocol contract"),
                        "loc": ("execution", "parameters", exc.parameter), "input": None}]) from exc
                raise PydanticCustomError("invalid_execution_parameters", "{reason}", {"reason": str(exc)}) from exc
        return self

    return create_model("RequestedPlan", __base__=PlanDetails,
                        __validators__={"validate_plan": validate_plan}, **fields)


class TaskDiagnosis(Contract):
    interpretation: str = Field(min_length=1, pattern=r"\S")
    hypotheses: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(min_length=1)


def diagnosis_response(sources):
    references = tuple(source.source for source in sources)
    return create_model("GroundedTaskDiagnosis", __base__=TaskDiagnosis,
        evidence=(list[Literal[references]], Field(min_length=1,
            description="Cite supplied source IDs. Hypotheses and missing evidence are not measurements.")))
