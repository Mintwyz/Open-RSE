"""Proposal generation method implementations."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import json
import random
from openrse.contracts import ProposalSpec, ProposalBatch, ScopeSpec
from openrse.methods import MethodServices
from openrse.proposal.interfaces import GenerateInput
from openrse.proposal.interfaces import complete, proposal_key, proposal_response
from openrse.proposal.methods.common import ActionMethod, active_rule_content
from openrse.proposal.methods.planning import planning_requirements
from openrse.research_state.recharness import STATE, initial_state


class EvidenceReasoningGenerator:
    def __init__(self, services: MethodServices):
        self.services = services
        self.reasoner = services.reasoner
        self.adapter = services.adapter

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        ctx = request.ctx
        batch = complete(self.reasoner, "generate_proposals", {
            "round_id": ctx.round_id, "count": request.count,
            "planning_method": self.services.config.methods.build_plan,
            "method_requirements": planning_requirements(self.services.config.methods.build_plan),
            "scope": request.scope.model_dump(mode="json"),
            "knowledge": request.knowledge.model_dump(mode="json"),
            "scenario": ctx.scenario.model_dump(mode="json", exclude={"behavior_checks"}),
            "behavior_observations": [{"name":check.name, "required":check.required}
                                      for check in ctx.scenario.behavior_checks],
            "previous_trial": ctx.previous_trial.model_dump(mode="json") if ctx.previous_trial else None,
            "proposal_instructions": (
                "Use the research goal and previous trial. Explain how its evidence informs this choice. "
                "For an open source-code intervention leave action empty. State the hypothesis, control, "
                "and an observable change; the repository agent will discover and edit the implementation."
                if ctx.scenario.source_mode == "source" else "Use the task's supported change space."
            ),
            "champion": ctx.champion.model_dump(mode="json") if ctx.champion else None,
            "research_rules": active_rule_content(self.services, ctx),
        }, proposal_response(request.count, source=ctx.scenario.source_mode == "source"), ProposalBatch)
        return batch


def unique_candidates(batch):
    candidates = {}
    for proposal in batch.proposals:
        if not all(value.strip() for value in (proposal.hypothesis, proposal.change_object, proposal.verification)):
            raise ValueError("A source candidate requires a hypothesis, change object and observable verification")
        key = proposal_key(proposal)
        candidates.setdefault(key, proposal.model_copy(update={
            "proposal_id": "source-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]}))
    return list(candidates.values())


def source_candidates(services, request, method):
    """Freeze a bounded, source-derived space rather than read adapter presets."""
    ctx = request.ctx
    payload = {"round_id": ctx.round_id, "count": min(20, max(2, request.count * 2)),
        "goal": ctx.scenario.goal, "source_mode": "source", "scope": request.scope.model_dump(mode="json"),
        "scenario": ctx.scenario.model_dump(mode="json", exclude={"behavior_checks"}),
        "knowledge": request.knowledge.model_dump(mode="json"),
        "champion": ctx.champion.model_dump(mode="json") if ctx.champion else None,
        "previous_trial": ctx.previous_trial.model_dump(mode="json") if ctx.previous_trial else None,
        "research_rules": active_rule_content(services, ctx),
        "search_method": method, "proposal_instructions": (
            "Construct a bounded explicit search space from this repository, research goal and evidence. "
            "Return distinct executable hypotheses spanning plausible parameter values or source interventions. "
            "Do not treat task preset settings as the entire search space. Leave action empty for source edits. "
            "Each candidate must state its control and observable verification; do not invent measurements.")}
    payload["planning_method"] = services.config.methods.build_plan
    payload["method_requirements"] = planning_requirements(services.config.methods.build_plan)
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    key = f"search_space:{ctx.round_id}:{method}"
    cached = services.store.get(key)
    if cached and cached["inputs_sha256"] == identity:
        return [ProposalSpec.model_validate(p) for p in cached["proposals"]]
    proposals = unique_candidates(complete(services.reasoner, "generate_proposals", payload,
        proposal_response(request.count, source=True, exact=False), ProposalBatch))
    if len(proposals) < request.count:
        raise ValueError("Source search space exhausted before requested distinct proposal count")
    services.store.set(key, {"inputs_sha256": identity, "proposals": [p.model_dump(mode="json") for p in proposals]})
    return proposals


class ExplicitSearchGenerator(ActionMethod):

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        if request.ctx.scenario.source_mode == "source" and not request.ctx.scenario.interventions:
            proposals = source_candidates(self.services, request, "explicit_search")
            random.Random(request.ctx.scenario.seed + int(request.ctx.round_id)).shuffle(proposals)
            proposals = self.apply_rules(request, proposals)
            return ProposalBatch(proposals=proposals[:request.count])
        actions = self.actions(request)
        random.Random(request.ctx.scenario.seed + int(request.ctx.round_id)).shuffle(actions)
        actions = self.apply_rules(request, actions)
        return action_batch(actions, request)


def action_batch(actions, request):
    if len(actions) < request.count:
        raise ValueError("Action space exhausted before requested proposal count")
    proposals = []
    interventions = {i.intervention_id: i for i in request.ctx.scenario.interventions}
    for action in actions[:request.count]:
        if interventions:
            entry = interventions[action["source_intervention"]]
            proposals.append(ProposalSpec(proposal_id=entry.intervention_id, **entry.model_dump(),
                expected_impact="Unmeasured until formal validation", evidence=[request.ctx.scenario.protocol_id]))
            continue
        key = json.dumps(action, sort_keys=True)
        proposals.append(ProposalSpec(proposal_id="action-" + hashlib.sha256(key.encode()).hexdigest()[:12],
            change_object=next(iter(action)), action=action, hypothesis=f"Evaluate configured change {key}",
            evidence=[request.ctx.scenario.protocol_id], expected_impact="Unmeasured ranking effect",
            verification="Compare fixed-protocol results against parent"))
    return ProposalBatch(proposals=proposals)


class LearnedGenerationGenerator(ActionMethod):

    def __call__(self, request: GenerateInput) -> ProposalBatch:
        from openrse.evolution.policy import load_model, predict
        active = request.ctx.capabilities.get("research_model")
        path = (active.artifacts.get("checkpoint") if active else None) or self.services.config.research_checkpoint
        bootstrap = active.artifacts.get("bootstrap_checkpoint") if active else None
        path = path or bootstrap
        if not path and request.ctx.scenario.source_mode == "source":
            seeds = source_candidates(self.services, request, "learned_cold_start")
            candidates = self.apply_rules(request, seeds)[:request.count]
            self.services.store.add_event("policy_cold_start", {"round": request.ctx.round_id,
                "reason": "No measured research policy yet; collect the first formal observation",
                "proposals": [p.proposal_id for p in candidates]})
            return ProposalBatch(proposals=candidates)
        weights = load_model(request.ctx, self.services.config)
        self.services.store.add_event("policy_inference", {"round":request.ctx.round_id,
            "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "checkpoint":str(path),
            "exploratory_bootstrap": bool(bootstrap and path == bootstrap)})
        if request.ctx.scenario.source_mode == "source":
            from openrse.evolution.policy import descriptor
            if weights.get("format_version", 1) != 2:
                raise ValueError("Source learned_generation requires a proposal-feature checkpoint; bootstrap from source observations")
            seeds = (action_batch(self.actions(request), request).proposals if request.ctx.scenario.interventions
                     else source_candidates(self.services, request, "learned_generation"))
            parent_score = request.ctx.champion.metrics[request.ctx.scenario.metric]
            ranked = sorted(seeds, key=lambda p: -predict(weights, descriptor(p), parent_score))
            parents = self.apply_rules(request, ranked)[:max(1, request.count)]
            scored = [{"proposal": p.model_dump(mode="json"), "predicted_gain": predict(weights, descriptor(p), parent_score)}
                      for p in parents]
            batch = complete(self.services.reasoner, "generate_proposals", {
                "round_id": request.ctx.round_id, "count": request.count, "search_method": "learned_mutation",
                "planning_method": self.services.config.methods.build_plan,
                "method_requirements": planning_requirements(self.services.config.methods.build_plan),
                "goal": request.ctx.scenario.goal, "scope": request.scope.model_dump(mode="json"),
                "scenario": request.ctx.scenario.model_dump(mode="json", exclude={"behavior_checks"}),
                "knowledge": request.knowledge.model_dump(mode="json"), "learned_parents": scored,
                "policy_evidence": {"training_count": weights.get("training_count"),
                    "exploratory_bootstrap": bool(bootstrap and path == bootstrap),
                    "interpretation": "Predicted gains guide exploration; formal evaluation measures candidate quality."},
                "research_rules": active_rule_content(self.services, request.ctx),
                "proposal_instructions": "Generate NEW source hypotheses by refining or combining the model-selected parents. "
                    "Do not return a parent unchanged or merely reorder the seed pool. Explain the concrete new intervention, "
                    "its control and observable verification. Leave action empty for source edits. Predictions are not measurements."
            }, proposal_response(request.count, source=True, excluded=[proposal_key(p) for p in seeds]), ProposalBatch)
            candidates = unique_candidates(batch)
            seeds_keys = {proposal_key(p) for p in seeds}
            if len(candidates) != request.count or any(proposal_key(p) in seeds_keys for p in candidates):
                raise ValueError("Learned generation must produce distinct new candidates, not reorder its seeds")
            self.services.store.add_event("policy_generation", {"round": request.ctx.round_id,
                "parents": scored, "generated": [p.model_dump(mode="json") for p in candidates],
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            return ProposalBatch(proposals=candidates)
        actions = sorted(self.apply_rules(request, self.actions(request)),
                         key=lambda action: -predict(weights, action, request.ctx.champion.metrics[request.ctx.scenario.metric]))
        return action_batch(actions, request)


def available_arms(config, state, round_number):
    history, settings = state["score_history"], config.recharness
    window = settings.stagnation_window
    stagnant = (len(history) > window and
                (history[-1] - history[-1-window]) / window <= settings.stagnation_threshold)
    room = config.budget.max_rounds - round_number >= settings.retune_rounds
    jump_open = stagnant and room and not state["pending"]
    return [arm for arm in settings.arms if not arm.jump or jump_open], jump_open


def route(config, state, round_id):
    arms, jump_open = available_arms(config, state, int(round_id))
    rng = random.Random(f"{config.scenario.seed}:recharness:{round_id}")
    samples = {arm.arm_id: rng.betavariate(*state["posteriors"].get(arm.arm_id, [1., 1.]))
               for arm in arms}
    chosen = sorted(arms, key=lambda arm: (-samples[arm.arm_id], arm.arm_id))[:config.proposal_count]
    return {"arms": [arm.arm_id for arm in chosen], "samples": samples,
            "jump_open": jump_open, "retuning": bool(state["pending"])}


def arm_scope(ctx, arm):
    return ScopeSpec(task_id=ctx.scenario.task_id, constraints=[*ctx.scenario.constraints,
        f"The bandit selected arm {arm.arm_id}: {arm.instruction} "
        "Generate and implement only this direction. Do not substitute another arm. "
        "Use one testable hypothesis and preserve the fixed data and validation protocol."])


class RoutedGenerator:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        ctx, store = request.ctx, self.services.store
        state = store.get(STATE) or initial_state(ctx)
        decision = route(self.services.config, state, ctx.round_id)
        decision.update(parent=ctx.champion.experiment_id, parent_code=ctx.champion.code_version)
        key = f"recharness:route:{ctx.round_id}"
        store.put_once(key, decision)
        if store.get(key) != decision:
            raise ValueError("RecHarness route changed within a frozen round")
        arms = {arm.arm_id: arm for arm in self.services.config.recharness.arms}
        proposals = []
        generator = EvidenceReasoningGenerator(self.services)
        for arm_id in decision["arms"]:
            scope = arm_scope(ctx, arms[arm_id])
            scope.constraints.extend(request.scope.constraints)
            scope.constraints.append("Experiment Skill (tentative lessons): " + str(state["skill"][-8:]))
            proposal = generator(replace(request, count=1, scope=scope)).proposals[0]
            proposals.append(proposal.model_copy(update={
                "proposal_id": f"rh-{ctx.round_id}-{arm_id}",
                "metadata": {"paper": "recharness", "arm_id": arm_id,
                             "group_id": ctx.round_id, "jump": arms[arm_id].jump}}))
        return ProposalBatch(proposals=proposals)
