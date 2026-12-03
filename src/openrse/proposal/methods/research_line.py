"""Generate, select and bind RecRSI Research Line hypotheses."""

import ast
import hashlib
import json
from collections import Counter
from dataclasses import replace
from typing import Literal

from pydantic import Field

from openrse.contracts import Contract, ExperimentPlan, ProposalBatch, ProposalSpec, Selection
from openrse.proposal.interfaces import GenerateInput, PlanInput, SelectInput, complete
from openrse.proposal.methods.mechanism_space import (
    MechanismProgram, MechanismSpace, Primitive, Text, resolve_program, source_symbols,
)
from openrse.proposal.methods.planning import scoped_plan
from openrse.tasks.autorse.source import differences
from openrse.tasks.base import InvalidProposalAction
from openrse.workflow import write_json


Role = Literal["mechanism_composer", "lineage_refiner", "falsification_designer", "frontier_architect"]
ROLE_INSTRUCTIONS: dict[Role, str] = {
    "mechanism_composer": "Prefer a compatible cross-axis COMPOSE. Explain how the mechanisms interact.",
    "lineage_refiner": "Use the most relevant measured lineage or mechanism feedback to refine the reference. "
                       "With no prior trial, propose a local refinement of the baseline.",
    "falsification_designer": "Prefer an isolated test whose observable result can distinguish a mechanism claim "
                              "from an alternative explanation, including a result that would refute the claim.",
    "frontier_architect": "Use the eligible peer proposals to identify an unexplored mechanism or composition. "
                          "Propose a coherent design distinct from the existing peer programs.",
}


class Hypothesis(Contract):
    program: MechanismProgram
    hypothesis: Text
    rationale: Text
    observable_prediction: Text
    verification: Text


class RoleResponse(Contract):
    hypothesis: Hypothesis | None
    abstention_reason: Text | None = None


class ResearchCandidate(Contract):
    proposal_id: str
    role: Role
    reference_experiment_id: str
    reference_code_version: str
    catalog_source_sha256: str
    hypothesis: Hypothesis
    primitives: list[Primitive]


class ResearchPool(Contract):
    candidates: list[ResearchCandidate]
    rejected: dict[Role, str] = Field(default_factory=dict)


def _pool_key(round_id):
    return f"recrsi:pool:{round_id}"


def _candidate(store, round_id, proposal_id):
    raw = store.get(_pool_key(round_id))
    if raw is not None:
        pool = ResearchPool.model_validate(raw)
        return next((item for item in pool.candidates if item.proposal_id == proposal_id), None)
    return None


def selected_mechanism(store, plan):
    if plan.kind != "formal":
        return None
    candidate = _candidate(store, plan.round_id, plan.proposal.proposal_id)
    if candidate and candidate.reference_experiment_id != plan.parent_id:
        raise ValueError("Research Line's construction reference differs from the experiment parent.")
    return candidate


def recorded_role(store, round_id):
    activated = store.get(f"round:{round_id}:active_plan")
    raw = store.get(f"execution_plan:{activated}") if activated else None
    if raw is None:
        return None
    candidate = selected_mechanism(store, ExperimentPlan.model_validate(raw))
    return candidate.role if candidate else None


def _program_key(program):
    interventions = sorted(program.interventions, key=lambda item: item.primitive_id)
    return json.dumps([item.model_dump(mode="json") for item in interventions], sort_keys=True)


def _proposal(candidate):
    hypothesis = candidate.hypothesis
    description = "; ".join(
        f"{primitive.axis} {primitive.primitive_id} at "
        + ", ".join(anchor.key for anchor in primitive.anchors)
        for primitive in candidate.primitives
    )
    return ProposalSpec(
        proposal_id=candidate.proposal_id,
        hypothesis=hypothesis.hypothesis,
        change_object=description,
        evidence=[f"reference:{candidate.reference_experiment_id}", f"mech_space:{candidate.catalog_source_sha256}",
                  hypothesis.rationale],
        expected_impact=hypothesis.observable_prediction,
        verification=hypothesis.verification,
    )


class ResearchLineGenerator:
    def __init__(self, services):
        self.services = services

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        store, ctx = self.services.store, request.ctx
        key = _pool_key(ctx.round_id)
        raw = store.get(key)
        if raw is None:
            pool = self._generate(request)
            store.put_once(key, pool.model_dump(mode="json"))
            raw = store.get(key)
        pool = ResearchPool.model_validate(raw)
        write_json(ctx.run_dir / "rounds" / ctx.round_id / "research_line.json", pool)
        if not pool.candidates:
            raise InvalidProposalAction("Research Line produced no feasible hypothesis; see research_line.json.")
        return ProposalBatch(proposals=[_proposal(candidate) for candidate in pool.candidates])

    def _generate(self, request):
        ctx, reference = request.ctx, request.ctx.champion
        if reference is None:
            raise InvalidProposalAction("Research Line requires a measured construction reference.")
        catalogs = [item.values for item in request.knowledge.diagnostics if item.kind == "recrsi_mechanism_space"]
        if len(catalogs) != 1:
            raise ValueError("Research Line requires one MechSpace catalog in retrieved knowledge.")
        space = MechanismSpace.model_validate(catalogs[0])
        workspace = reference.artifacts.workspace
        symbols = {}
        for path in {anchor.path for primitive in space.primitives.values() for anchor in primitive.anchors}:
            if (workspace / path).is_file():
                symbols[path] = source_symbols(workspace / path)
        feasible_ids = [primitive.primitive_id for primitive in space.primitives.values()
                        if all(anchor.symbol in symbols.get(anchor.path, {}) for anchor in primitive.anchors)]
        payload = {
            "goal": ctx.scenario.goal, "constraints": request.scope.constraints,
            "reference": {"experiment_id": reference.experiment_id, "code_version": reference.code_version,
                          "metrics": reference.metrics},
            "catalog": {**space.model_dump(mode="json", exclude={"primitives", "rejected"}),
                        "primitives": [space.primitives[key].model_dump(mode="json") for key in feasible_ids]},
            "historical_feedback": [entry.model_dump(mode="json") for entry in request.knowledge.memories[-6:]],
            "diagnostics": [item.model_dump(mode="json") for item in request.knowledge.diagnostics
                            if item.kind != "recrsi_mechanism_space"],
            "previous_trial": ctx.previous_trial.model_dump(mode="json") if ctx.previous_trial else None,
            "grammar": "SELECT one primitive or COMPOSE two or three distinct axes, with no incompatible pair "
                       "and at most two distinct source targets. Count the union of all listed path:symbol anchors, "
                       "including both anchors of a two-target primitive. Copy the exact IDs and choose one allowed value "
                       "for each declared parameter. Reuse the reference's training and scoring protocol. "
                       "A prediction must be observable, with an executable check independent of formal scores. "
                       "If you cannot propose a feasible design, return a null hypothesis and explain why.",
        }
        pool = ResearchPool(candidates=[])
        seen = set()
        for role, instruction in ROLE_INSTRUCTIONS.items():
            if not feasible_ids:
                pool.rejected[role] = "The reference has no remaining catalog anchors."
                continue
            role_key = f"{_pool_key(ctx.round_id)}:{role}"
            raw = self.services.store.get(role_key)
            if raw is None:
                response = complete(self.services.reasoner, "research_line", {
                    **payload, "role": role, "role_instruction": instruction,
                    "peers": [entry.model_dump(mode="json") for entry in pool.candidates]
                    if role == "frontier_architect" else [],
                }, RoleResponse, RoleResponse)
                self.services.store.put_once(role_key, response.model_dump(mode="json"))
                raw = self.services.store.get(role_key)
            response = RoleResponse.model_validate(raw)
            hypothesis = response.hypothesis
            if hypothesis is None:
                pool.rejected[role] = response.abstention_reason or "Role did not propose a hypothesis."
                continue
            try:
                primitives = resolve_program(space, hypothesis.program)
                if any(primitive.primitive_id not in feasible_ids for primitive in primitives):
                    raise ValueError("A selected mutation target is absent from the reference.")
                signature = _program_key(hypothesis.program)
                if signature in seen:
                    raise ValueError("Duplicate program and parameter settings in the current pool.")
            except ValueError as exc:
                pool.rejected[role] = str(exc)
                continue
            seen.add(signature)
            identity = [reference.experiment_id, reference.code_version, space.source_sha256, signature]
            proposal_id = "recrsi-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]
            pool.candidates.append(ResearchCandidate(
                proposal_id=proposal_id, role=role, reference_experiment_id=reference.experiment_id,
                reference_code_version=reference.code_version, catalog_source_sha256=space.source_sha256,
                hypothesis=hypothesis, primitives=primitives,
            ))
        return pool


class RoleCoverageSelector:
    def __init__(self, services):
        self.store = services.store

    def __call__(self, request: SelectInput) -> Selection:
        ctx = request.ctx
        pool = ResearchPool.model_validate(self.store.get(_pool_key(ctx.round_id)))
        ids = {item.proposal_id for item in request.proposals.proposals}
        candidates = [item for item in pool.candidates if item.proposal_id in ids]
        if len(candidates) != len(ids) or not candidates:
            raise ValueError("Role coverage selection requires the recorded Research Line pool.")
        inherited = (self.store.get("continuation") or {}).get("research_line", {}).get("role_history", [])
        previous = [*inherited, *(recorded_role(self.store, f"{n:03d}") for n in range(1, int(ctx.round_id)))]
        window_size = len(ROLE_INSTRUCTIONS)
        window_start = len(previous) // window_size * window_size
        window = Counter(previous[window_start:])
        total = Counter(previous)
        priority = {role: index for index, role in enumerate(ROLE_INSTRUCTIONS)}
        winner = min(candidates, key=lambda item: (window[item.role], total[item.role], priority[item.role]))
        return Selection(proposal_id=winner.proposal_id, rationale=(
            f"Selected {winner.role} on {winner.reference_experiment_id}; "
            f"{window[winner.role]} earlier slots in this {window_size}-round block, "
            f"{total[winner.role]} earlier slots overall. {winner.hypothesis.rationale}"
        ))


class MechanismPlanBuilder:
    def __init__(self, services):
        self.services = services

    def __call__(self, request: PlanInput):
        candidate = _candidate(self.services.store, request.ctx.round_id, request.proposal.proposal_id)
        reference = request.ctx.champion
        if candidate is None or reference is None or (
            candidate.reference_experiment_id, candidate.reference_code_version
        ) != (reference.experiment_id, reference.code_version):
            raise InvalidProposalAction("The selected program is missing or its construction reference has changed.")
        contract = candidate.model_dump(mode="json")
        evidence = request.knowledge.model_copy(update={"diagnostics": [
            item for item in request.knowledge.diagnostics if item.kind != "recrsi_mechanism_space"
        ]})
        details = scoped_plan(self.services, replace(request, knowledge=evidence), "recrsi_mechanism",
                              mechanism=contract)
        allowed_files = sorted({anchor.path for primitive in candidate.primitives for anchor in primitive.anchors})
        task = (
            "Implement the frozen RecRSI program below on this construction reference. "
            f"Edit only {', '.join(allowed_files)}. Change every listed symbol and preserve other existing symbols. "
            "Keep the declared parameter values, launcher, training budget and evaluation protocol. "
            "Use the implementation notes only where consistent with this frozen program.\n"
            + json.dumps(contract, ensure_ascii=False, sort_keys=True)
            + "\nImplementation notes:\n" + details.implementation_task
        )
        return details.model_copy(update={"implementation_task": task})


def validate_mechanism_implementation(candidate, parent, workspace):
    anchors = {anchor.key: anchor for primitive in candidate.primitives for anchor in primitive.anchors}
    paths = {anchor.path for anchor in anchors.values()}
    if outside := sorted(differences(parent, workspace) - paths):
        raise ValueError(f"RecRSI implementation edited files outside its recorded program: {', '.join(outside)}")
    before = {path: source_symbols(parent / path) for path in paths}
    try:
        after = {path: source_symbols(workspace / path) for path in paths if (workspace / path).is_file()}
    except SyntaxError as exc:
        raise ValueError(f"RecRSI implementation is not valid Python: {exc}") from exc
    for key, anchor in sorted(anchors.items()):
        old = before[anchor.path].get(anchor.symbol)
        new = after.get(anchor.path, {}).get(anchor.symbol)
        if old is None or new is None or ast.dump(old) == ast.dump(new):
            raise ValueError(f"RecRSI implementation did not change the recorded source symbol {key}.")
    for path in sorted(paths):
        current = after.get(path, {})
        for symbol, old in before[path].items():
            key = f"{path}:{symbol}"
            if key in anchors:
                continue
            new = current.get(symbol)
            if new is None or ast.dump(old) != ast.dump(new):
                raise ValueError(f"RecRSI implementation edited a source symbol outside its program: {key}.")
