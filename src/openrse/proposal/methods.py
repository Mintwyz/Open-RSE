"""Independent proposal method instances and explicit knowledge composition."""

from __future__ import annotations
import hashlib
import json
import math
import random
from openrse.contracts import ExperimentPlan, ProposalSpec, PlanDetails, ProposalBatch, ScopeSpec, Selection
from openrse.methods import MethodRegistry, MethodServices
from openrse.methods import method_prompt
from openrse.proposal.interfaces import GenerateInput, PlanInput, ScopeInput, SelectInput
from openrse.proposal.interfaces import complete, plan_response, proposal_key, proposal_response, selection_response
from openrse.proposal.knowledge import PaperRetrieval, TaskDiagnostics, HistoricalExperience, combine_knowledge


class OpenScopeResolver:
    """Explore freely while retaining every boundary supplied by the task."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: ScopeInput) -> ScopeSpec:
        return ScopeSpec(task_id=request.ctx.scenario.task_id,
                         constraints=list(request.ctx.scenario.constraints), exploration_mode="open")


class ConstrainedScopeResolver:
    """Require and retain an explicit set of task constraints."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: ScopeInput) -> ScopeSpec:
        if not request.ctx.scenario.constraints:
            raise ValueError("Explicitly constrained exploration requires task constraints.")
        return ScopeSpec(task_id=request.ctx.scenario.task_id,
                         constraints=list(request.ctx.scenario.constraints), exploration_mode="constrained")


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


def active_rule_content(services, ctx):
    from openrse.evolution.policy import active_rules, record_use
    rules = active_rules(services, ctx)
    record_use(services, ctx, rules, "reasoning_context", delivery="full_rule_content")
    return rules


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


class ActionMethod:
    def __init__(self, services):
        self.services = services

    def actions(self, request):
        if request.ctx.scenario.interventions:
            return [{"source_intervention": i.intervention_id} for i in request.ctx.scenario.interventions]
        actions = self.services.adapter.actions(request.ctx)
        domain = self.services.config.methods.build_plan.removesuffix("_plan")
        key = getattr(self.services.adapter, "plan_keys", {}).get(domain)
        return [a for a in actions if not key or key in a]


    def apply_rules(self, request, actions):
        from openrse.evolution.policy import prioritize
        return prioritize(self.services, request.ctx, actions, "generate_proposals")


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


class ModelEstimateSelector:
    def __init__(self, services: MethodServices):
        self.services = services
        self.reasoner = services.reasoner

    def __call__(self, request: SelectInput) -> Selection:
        return complete(self.reasoner, "select_proposal", {
            **method_prompt("model_estimate"),
            "method_requirements": planning_requirements(self.services.config.methods.build_plan),
            "goal": request.ctx.scenario.goal,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "proposals": request.proposals.model_dump(mode="json")["proposals"],
            "capabilities": {k: v.model_dump(mode="json") for k,v in request.ctx.capabilities.items()},
            "statistics": self.services.store.get("action_statistics", {}),
            "knowledge": request.knowledge.model_dump(mode="json"),
            "research_rules": active_rule_content(self.services, request.ctx),
        }, selection_response(request.proposals.proposals), Selection)


class ProbeScreeningSelector(ActionMethod):

    def __call__(self, request: SelectInput) -> Selection:
        from openrse.runtime.budget import BudgetExceeded, child_budget, completion_groups

        ctx = request.ctx
        scored = []
        evidence = []
        measurements = {}
        ledger = getattr(getattr(self.services, "runner", None), "ledger", None)
        config = self.services.config.budget
        reserve = config.formal_reserve_calls + len(completion_groups(
            self.services.config, request, purpose="screening")) * min(
                self.services.config.agent_step_limit, config.min_agent_calls)
        try:
            with child_budget(ledger, f"screening:{ctx.round_id}", max_calls=config.probe_max_calls,
                              reserve_calls=reserve):
                self._measure(request, scored, evidence, measurements)
        except BudgetExceeded as exc:
            if exc.scope != "sub_budget":
                raise
            # A local screening limit must preserve measured candidates and the formal allowance.
            for index, proposal in enumerate(request.proposals.proposals):
                experiment_id = f"probe-{ctx.round_id}-{index}"
                if experiment_id not in measurements:
                    measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                        "status": "not_measured", "reason": str(exc), "budget_scope": exc.scope}
            self.services.store.add_event("probe_budget_stopped", {
                "round": ctx.round_id, "valid_probes": len(scored), "message": str(exc)})
        self.services.store.set(f"probe_selection:{ctx.round_id}", {"candidates": measurements, "evidence": evidence})
        if not scored:
            raise ProbeSelectionError("All measured probes failed", evidence)
        _, proposal_id, experiment, code = min(scored)
        return Selection(proposal_id=proposal_id, rationale=f"Best measured score among {len(scored)} valid probes",
                          probe_experiment_id=experiment, probe_code_version=code,
                          probe_evidence={"experiment_id": experiment, **measurements[experiment]})

    def _measure(self, request, scored, evidence, measurements):
        from openrse.runtime.budget import BudgetExceeded, child_budget

        ledger = getattr(getattr(self.services, "runner", None), "ledger", None)
        pool = self.services.config.budget.probe_max_calls
        calls = max(1, pool // max(1, len(request.proposals.proposals))) if pool is not None else None
        for index, proposal in enumerate(request.proposals.proposals):
            experiment_id = f"probe-{request.ctx.round_id}-{index}"
            scope_key = None
            try:
                with child_budget(ledger, f"probe-candidate:{experiment_id}", max_calls=calls):
                    scope_key = ledger.active_budget_key() if ledger is not None and calls is not None else None
                    self._measure_one(request, index, proposal, scored, evidence, measurements)
            except BudgetExceeded as exc:
                if exc.scope != "sub_budget" or scope_key is None or exc.budget_key != scope_key:
                    raise
                reference = f"result:{experiment_id}"
                actual = self.services.store.get(reference)
                if actual is not None:
                    if reference not in evidence:
                        evidence.append(reference)
                    measurements.setdefault(experiment_id, {"proposal_id": proposal.proposal_id,
                        "status": actual.get("disposition", actual.get("status")), "reference": reference,
                        "reason": actual.get("error") or str(exc), "budget_scope": exc.scope})
                else:
                    measurements.setdefault(experiment_id, {"proposal_id": proposal.proposal_id,
                        "status": "not_measured", "reason": str(exc), "budget_scope": exc.scope})
                self.services.store.add_event("probe_candidate_budget_stopped", {
                    "experiment_id": experiment_id, "message": str(exc), "budget_key": scope_key})

    def _measure_one(self, request, index, proposal, scored, evidence, measurements):
        ctx = request.ctx
        if ctx.scenario.source_mode != "source" and not proposal.action and not proposal.intervention_id:
            raise ValueError("Probe screening requires executable action proposals")
        experiment_id = f"probe-{ctx.round_id}-{index}"
        prior_failure = self.services.store.get(f"probe_planning_failed:{experiment_id}")
        if prior_failure:
            evidence.append(f"result:{experiment_id}")
            measurements[experiment_id] = prior_failure
            return
        if ctx.scenario.source_mode == "source":
            from openrse.methods import build_registry
            from openrse.proposal.steps import BuildPlanStep
            budget = ctx.scenario.probe_execution
            # Phase is explicit; keep the original formal scenario as the reference.
            probe_ctx = ctx
            probe_scope = ScopeSpec(task_id=ctx.scenario.task_id, constraints=[*ctx.scenario.constraints,
                "This is a screening probe. Use the supplied execution budget equally for every candidate. "
                "Leave unspecified probe limits unset; the task execution protocol supplies its bounded defaults. "
                "Do not change the formal evaluation protocol or treat a probe score as a formal result."])
            from openrse.tasks.base import InvalidProposalAction
            from pydantic import ValidationError
            try:
                details = BuildPlanStep(self.services, build_registry()).run(
                    PlanInput(probe_ctx, proposal, probe_scope, request.knowledge, kind="probe"), scope_id=f"{experiment_id}:plan")
            except (InvalidProposalAction, ValidationError) as exc:
                # An invalid candidate plan must not suppress another candidate's measurement.
                # The step receipt retains the error; provider/budget/system errors propagate.
                reference = f"result:{experiment_id}"
                from openrse.contracts import ArtifactBundle, ExperimentResult
                from openrse.execution.methods import safe_diagnostic
                from openrse.workflow import write_json
                reason = (str(exc) if isinstance(exc, InvalidProposalAction) else
                          json.dumps(exc.errors(include_input=False, include_context=False, include_url=False)))
                reason = safe_diagnostic(self.services, {"reason": reason})["reason"][:3000]
                directory = ctx.run_dir / "rounds" / ctx.round_id / "experiments" / experiment_id
                failed_plan = ExperimentPlan(kind="probe", round_id=ctx.round_id,
                    experiment_id=experiment_id, parent_id=ctx.champion.experiment_id,
                    protocol_id=ctx.scenario.protocol_id, proposal=proposal, constraints=ctx.scenario.constraints,
                    details=PlanDetails(implementation_task="Planning failed before executable instructions were accepted.",
                        changes=proposal.action, execution=budget,
                        checks=["Planning failure; this record was not submitted for execution."]))
                failed = ExperimentResult(experiment_id=experiment_id, round_id=ctx.round_id, kind="probe",
                    status="failed", disposition="infeasible", stage="build_plan", protocol_id=ctx.scenario.protocol_id,
                    error="Probe planning failed: " + reason,
                    artifacts=ArtifactBundle(workspace=directory / "workspace"))
                self.services.store.put_once(f"execution_plan:{experiment_id}", failed_plan.model_dump(mode="json"))
                self.services.store.put_once(reference, failed.model_dump(mode="json"))
                write_json(directory / "plan.json", failed_plan)
                write_json(directory / "result.json", failed)
                evidence.append(reference)
                measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                    "status": "planning_failed", "error_type": type(exc).__name__, "reason": reason, "reference": reference,
                    "step_reference": f"step:{experiment_id}:plan:build_plan"}
                self.services.store.put_once(f"probe_planning_failed:{experiment_id}", measurements[experiment_id])
                return
            # Equal budgets are a selector invariant, not a candidate's preference.
            execution = details.execution.model_dump(exclude_unset=True, exclude_none=True)
            limits = budget.model_dump(exclude_unset=True, exclude_none=True)
            for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users",
                          "timeout_seconds", "initialization"):
                execution.pop(field, None)
                if field in limits:
                    execution[field] = limits[field]
            details = details.model_copy(update={"execution": type(details.execution).model_validate(execution)})
        else:
            details = PlanDetails(implementation_task=f"Apply {proposal.action}" if proposal.action else proposal.hypothesis,
                                  changes=proposal.action, checks=[proposal.verification])
        plan = ExperimentPlan(kind="probe", round_id=ctx.round_id,
            experiment_id=experiment_id, parent_id=ctx.champion.experiment_id,
            protocol_id=ctx.scenario.protocol_id, proposal=proposal,
            constraints=probe_scope.constraints if ctx.scenario.source_mode == "source" else ctx.scenario.constraints,
            details=details)
        result = self.services.run_experiment(plan, ctx)
        reference = f"result:{experiment_id}"
        evidence.append(reference)
        if result.disposition in {"budget_exhausted", "cancelled"}:
            from openrse.runtime.budget import BudgetExceeded
            last = result.attempts[-1].evidence if result.attempts else {}
            measurements[experiment_id] = {"proposal_id": proposal.proposal_id,
                "status": result.disposition, "reference": reference, "reason": result.error}
            raise BudgetExceeded(result.error or result.disposition,
                                 scope="cancelled" if result.disposition == "cancelled" else last.get("budget_scope", "task"),
                                 budget_key=last.get("budget_key"))
        if result.disposition == "framework_error":
            from openrse.execution.interfaces import FrameworkFailure
            raise FrameworkFailure({"message": result.error or "Probe shared execution failed", "result": reference})
        if result.protocol_id != ctx.scenario.protocol_id:
            raise ValueError("Probe result protocol differs from the planned protocol")
        measurements[experiment_id] = {"proposal_id": proposal.proposal_id, "status": result.status,
            "metrics": result.metrics, "checks_passed": result.checks_passed, "reference": reference}
        score = result.metrics.get(ctx.scenario.metric)
        if result.status == "success" and result.checks_passed and score is not None and math.isfinite(score):
            from openrse.runtime.research_context import execution_evidence
            execution_checks = result.attempts[-1].evidence if result.attempts else {}
            measurements[experiment_id].update(
                execution=execution_evidence(self.services, ctx, plan)["candidate_execution"],
                code_version=result.code_version,
                artifacts=result.artifacts.model_dump(mode="json"),
                observations=[feedback.model_dump(mode="json") for feedback in result.analysis.feedback]
                             if result.analysis else [],
                intent_checks=execution_checks.get("implementation", {}).get("intent_checks", []),
                mechanism_checks=execution_checks.get("training", {}).get("mechanism_checks", []),
                observation_issues=execution_checks.get("observation_issues", {}))
            scored.append((score if ctx.scenario.direction == "min" else -score, proposal.proposal_id,
                           plan.experiment_id, result.code_version))


class ProbeSelectionError(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class FeaturePlanBuilder(ActionMethod):

    def __call__(self, request: PlanInput) -> PlanDetails:
        return scoped_plan(self.services, request, "feature")


class ModelPlanBuilder(ActionMethod):

    def __call__(self, request: PlanInput) -> PlanDetails:
        return scoped_plan(self.services, request, "model")


def scoped_plan(services, request, domain):
    return finish_plan(services, request, complete(services.reasoner, "build_plan", {
        "round_id":request.ctx.round_id, "planning_domain":domain,
        "goal": request.ctx.scenario.goal, "source_mode": request.ctx.scenario.source_mode,
        "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
        "proposal":request.proposal.model_dump(mode="json"),
        "constraints":request.scope.constraints, "knowledge":request.knowledge.model_dump(mode="json"),
        "execution_budget": execution_budget(request.ctx.scenario),
        **planning_execution_context(services, request),
        "observation_requirements": observation_requirements(services),
        "research_rules": active_rule_content(services, request.ctx),
        "planning_instructions": "Locate changes from the current source rather than preset task actions. "
            "State a falsifiable hypothesis, control, concrete implementation and executable observations. "
            "Observation expectations must describe the intended behavior before implementation, not merely check that files changed. "
            "Use the supplied execution limits; do not change the evaluator or protected data.",
        "checks_required": ("features derived from allowed training inputs; same transform and schema at inference; "
                            "evidence the feature reaches the model" if domain == "feature"
                            else "tensor dimensions, actual forward/gradient participation, checkpoint round trip")},
        requested_plan(services, request), PlanDetails))


def requested_plan(services, request):
    from functools import partial
    from openrse.execution.interfaces import observation_capabilities
    from openrse.evolution.policy import active_rules, matches
    rule_observations = {"rule-" + hashlib.sha256(rule["id"].encode("utf-8")).hexdigest()[:16]: rule["check"]
        for rule in active_rules(services, request.ctx)
        if rule["kind"] == "require_check" and matches(rule, request.proposal)}
    capabilities = getattr(services.adapter, "execution_capabilities", None)
    validate_parameters = getattr(services.adapter, "validate_execution_parameters", None)
    resolver = getattr(services.adapter, "resolve_execution_spec", None)
    from openrse.runtime.research_context import experiment_context
    controls = experiment_context(services, request.ctx, request.kind)["effective_execution"]
    frozen = None
    if (request.selection and request.selection.probe_experiment_id
            and services.config.probe_selection == "implementation"):
        raw = services.store.get("execution_plan:" + request.selection.probe_experiment_id)
        if raw is None:
            raise ValueError("Selected implementation lacks its frozen probe plan")
        probe = ExperimentPlan.model_validate(raw)
        if probe.proposal != request.proposal or probe.kind != "probe":
            raise ValueError("Selected implementation belongs to a different proposal")
        frozen = probe.details.observations
    return plan_response(request, observation_requirements(services)["required_kinds"],
        parent_control_supported=getattr(services.adapter, "supports_parent_ranking_control", False),
        execution_capabilities=capabilities(request.ctx.scenario) if callable(capabilities) else None,
        observation_capabilities=observation_capabilities(services.adapter, request.ctx.scenario),
        required_rule_observations=rule_observations,
        parameter_validator=partial(validate_parameters, request.ctx.scenario) if callable(validate_parameters) else None,
        execution_controls=controls,
        execution_validator=partial(resolver, request.ctx.scenario, request.kind) if callable(resolver) else None,
        frozen_observations=frozen)


def planning_execution_context(services, request):
    """Expose the actual parameter injection contract and the measured selection to every planner."""
    from openrse.runtime.research_context import execution_evidence
    capabilities = getattr(services.adapter, "execution_capabilities", None)
    from openrse.runtime.research_context import experiment_context
    purpose = experiment_context(services, request.ctx, request.kind)
    return {"experiment_purpose": purpose, "execution_budget": purpose["effective_execution"],
        "method_requirements": planning_requirements(services.config.methods.build_plan),
        "execution_capabilities": capabilities(request.ctx.scenario) if callable(capabilities) else {},
        "research_execution": execution_evidence(services, request.ctx, None,
            selected_probe_id=request.selection.probe_experiment_id if request.selection else None),
        "selected_probe": request.selection.probe_evidence if request.selection else None,
        "selected_probe_plan": services.store.get("execution_plan:" + request.selection.probe_experiment_id)
            if request.selection and request.selection.probe_experiment_id else None,
        "probe_selection": services.config.probe_selection,
        "execution_instructions": "Research parameters are passed through execution.parameters using the supplied encoding. "
            "A valid parameter-only experiment does not require a source edit. Inspect the actual launcher and declared CLI. "
            "For a selected measured probe retain its research parameters and entrypoint; use the formal execution budget. "
            "In implementation selection reuse the measured source exactly. Omit observations to inherit the frozen probe observations; "
            "do not redesign or repair the selected algorithm in the formal plan. Record discovered algorithmic "
            "improvements for the next research round. Native training receipts already verify requested "
            "execution parameters and consumed budgets; avoid duplicating these with a synthetic training pipeline. "
            "Research observations record supported, refuted, checker-error or unavailable evidence, not mandatory score gains. "
            "Check phase consistency before freezing: a zero-initialized residual contributes zero before training; "
            "intent can check its wiring, shapes and learnability, while nonzero contribution or trained ablation "
            "belongs in mechanism after training. Do not require pre-training ablation to change a deliberately zero output. "
            "For warmup distinguish first-step lr, peak/base lr and terminal lr, stating the step indexing. "
            "Ensure the intended schedule satisfies each frozen value; do not repair a contradiction by reinterpreting "
            "first-step as peak after execution. These are planning requirements, not additional training runs. "
            "Fixing an initialization seed is reproducible; resetting the same random seed before each forward pass "
            "reproduces dropout masks. Assess stochastic participation using consecutive calls without resetting the seed."}


def execution_budget(scenario):
    execution = getattr(scenario, "execution", None)
    return execution.model_dump(mode="json") if execution is not None else {}


def observation_requirements(services):
    from openrse.execution.interfaces import observation_capabilities
    methods = services.config.methods
    required = []
    if methods.implement_and_check == "intent_verification":
        required.append("intent")
    if methods.run_training == "mechanism_verification":
        required.append("mechanism")
    return {"required_kinds": required,
        "capabilities": observation_capabilities(services.adapter, services.config.scenario),
        "binding_instructions": "Bind execution observations to a capability, its listed inputs and a comparison. "
            "Result Analyzer computes task-defined fixed segments after formal scoring. "
            "Keep segment questions and expected metric gains in the research hypothesis; do not add segment observations "
            "or diagnostic completeness requirements to execution checks. "
            "The capability fixes the executor and phase. Task preflight observations execute in the trusted evaluation job. "
            "Use invariance for behavior the parent already satisfies. For change, state parent_behavior and candidate_behavior "
            "from source evidence, and test a difference the actual parent fails. A baseline output invariant is not a new mechanism. "
            "Use measurement for post-evaluation metrics, with improvement recorded as a research outcome. "
            "Every quantity in question/criterion must be obtainable from declared inputs. "
            "Keep missing provenance counters out of required grouping criteria. "
            "Task preflight criteria must express exactly the advertised check and its structured control parameters.",
        "execution_phases": {
        "cpu_intent": {"when": "after implementation, before candidate training",
            "available": "candidate and parent source; synthetic CPU inputs; existing parent receipts and weights",
            "unavailable": "trained candidate checkpoint, candidate training measurements or formal scores"},
        "cpu_mechanism": {"when": "after candidate training, before formal evaluation",
            "available": "candidate and parent source, training receipts and checkpoints; synthetic CPU inputs",
            "unavailable": "candidate formal scores or formal labels"},
        "segments": {"when": "after formal evaluation",
            "available": "sanitized public metadata, aligned predictions and evaluator-computed group metrics",
            "unavailable": "formal labels in the task-defined grouping program",
            "execution_gate": False}},
        "cpu_observer_environment": {"device": "cpu", "task_data_environment": False,
            "instruction": "cpu_intent and cpu_mechanism have no GPU or OPENRSE_INPUT. Use small synthetic inputs or supplied artifacts; "
                "do not require the configured training data loader or launch training inside a check."},
        "instruction":
        "For each required kind, include an observation with a stable name, research question and falsifiable criterion. "
        "Describe observable behavior using candidate/parent roles and the supplied artifact maps; do not freeze "
        "temporary absolute paths or incidental source/function names into a new criterion. "
        "Freeze what is to be observed, not a guessed source function name. The executor will resolve code and run the check. "
        "Each criterion must be decidable using the inputs available at its execution phase. "
        "Algorithmic score improvement is a research hypothesis assessed after formal evaluation, not an intent/mechanism gate. "
        "A mechanism criterion must establish actual participation, not only a changed setting or file. "
        "Post-evaluation diagnosis reports available evidence and unresolved questions separately from execution validity."}


def finish_plan(services, request, details):
    from openrse.evolution.policy import plan_checks
    if (request.selection and request.selection.probe_experiment_id
            and services.config.probe_selection == "implementation"):
        raw = services.store.get("execution_plan:" + request.selection.probe_experiment_id)
        if raw is None:
            raise ValueError("Selected implementation lacks its frozen probe plan")
        probe = ExperimentPlan.model_validate(raw)
        if probe.proposal != request.proposal or probe.kind != "probe":
            raise ValueError("Selected implementation belongs to a different proposal")
        details = details.model_copy(update={
            "observations": probe.details.observations,
            "implementation_task": "Reuse the selected measured probe source unchanged. "
                                   "Run the formal training budget and fixed evaluation protocol.",
        })
    if request.ctx.scenario.source_mode == "source" and hasattr(details, "execution"):
        capabilities = getattr(services.adapter, "execution_capabilities", None)
        encoding = capabilities(request.ctx.scenario).get("parameters", {}).get("encoding", "scalar_cli") if callable(capabilities) else "scalar_cli"
        details = bind_selected_execution(request, details, parameter_encoding=encoding)
        from openrse.runtime.research_context import experiment_context
        defaults = {key: value for key, value in experiment_context(services, request.ctx, request.kind)["effective_execution"].items()
                    if value is not None}
        supplied = details.execution.model_dump(exclude_unset=True, exclude_none=True)
        parameters = {**defaults.get("parameters", {}), **supplied.get("parameters", {})}
        merged = {**defaults, **supplied, "parameters": parameters}
        for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users", "timeout_seconds"):
            maximum = defaults.get(field)
            if maximum is not None and merged.get(field, maximum) > maximum:
                raise ValueError(f"Plan {field} exceeds the declared task execution budget")
        for field in ("training_user_limit", "initialization"):
            if field in defaults and merged.get(field) != defaults[field]:
                raise ValueError(f"Plan {field} differs from the fixed task execution control")
        details = details.model_copy(update={"execution": type(details.execution).model_validate(merged)})
        validate_parameters = getattr(services.adapter, "validate_execution_parameters", None)
        if callable(validate_parameters):
            validate_parameters(request.ctx.scenario, details.execution.parameters, entrypoint=details.execution.entrypoint)
        kinds = {observation.kind for observation in details.observations if observation.required}
        missing = set(observation_requirements(services)["required_kinds"]) - kinds
        if missing:
            raise ValueError("Source plan lacks required frozen observations: " + ", ".join(sorted(missing)))
    return plan_checks(services, request, details)


def bind_selected_execution(request, details, *, parameter_encoding="scalar_cli"):
    """Keep the selected intervention while allowing the formal task's independent budget."""
    selected = request.selection.probe_evidence if request.selection else {}
    if not selected:
        return details
    if selected.get("proposal_id") != request.proposal.proposal_id:
        raise ValueError("Selected probe evidence refers to a different proposal")
    chosen = selected["execution"]
    parameters = chosen.get("parameters", {})
    supplied = details.execution.parameters
    from openrse.proposal.interfaces import equivalent_parameters
    if supplied and not equivalent_parameters(supplied, parameters, encoding=parameter_encoding):
        raise ValueError("Formal plan changed the selected probe research parameters")
    if details.execution.entrypoint is not None and details.execution.entrypoint != chosen.get("entrypoint"):
        raise ValueError("Formal plan changed the selected probe entrypoint")
    update = {"parameters": parameters, "entrypoint": chosen.get("entrypoint")}
    if request.ctx.scenario.execution.initialization is None:
        update["initialization"] = chosen.get("initialization")
    return details.model_copy(update={"execution": details.execution.model_copy(update=update)})


class TrainingPlanBuilder:
    """Plan training objectives, sampling and parameters with executable observations."""

    def __init__(self, services: MethodServices):
        self.services = services
        self.reasoner = services.reasoner

    def __call__(self, request: PlanInput) -> PlanDetails:
        return finish_plan(self.services, request, complete(self.reasoner, "build_plan", {
            "round_id": request.ctx.round_id, "proposal": request.proposal.model_dump(mode="json"),
            "goal": request.ctx.scenario.goal,
            "source_mode": request.ctx.scenario.source_mode,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "constraints": request.scope.constraints,
            "knowledge": request.knowledge.model_dump(mode="json"),
            "execution_budget": execution_budget(request.ctx.scenario),
            **planning_execution_context(self.services, request),
            "observation_requirements": observation_requirements(self.services),
            "research_rules": active_rule_content(self.services, request.ctx),
            "planning_domain": "training",
            "planning_instructions": (
                "Plan training/configuration changes for the selected proposal, including optimization settings "
                "and independently executable observations of the effective training settings. "
                "Freeze expected behavior before implementation. Preserve task constraints, execution budget and fixed evaluation protocol. "
                + ("State how to train and check the selected hypothesis. Let the implementation agent locate "
                   "the source changes needed for that hypothesis." if request.ctx.scenario.source_mode == "source"
                   else "Do not introduce feature-pipeline or model-architecture changes.")
            ),
        }, requested_plan(self.services, request), PlanDetails))


class DecodingPlanBuilder:
    """Plan fixed-checkpoint decoding changes using source and measured evidence."""
    def __init__(self, services):
        self.services = services
        self.reasoner = services.reasoner
        self.adapter = services.adapter

    def __call__(self, request: PlanInput) -> PlanDetails:
        control_supported = getattr(self.adapter, "supports_parent_ranking_control", False)
        return finish_plan(self.services, request, complete(self.reasoner, "build_plan", {
            "round_id": request.ctx.round_id, "proposal": request.proposal.model_dump(mode="json"),
            "goal": request.ctx.scenario.goal,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "constraints": request.scope.constraints, "knowledge": request.knowledge.model_dump(mode="json"),
            "planning_domain": "decoding",
            "execution_budget": execution_budget(request.ctx.scenario),
            **planning_execution_context(self.services, request),
            "observation_requirements": observation_requirements(self.services),
            "research_rules": active_rule_content(self.services, request.ctx),
            **({"task_protocol": self.adapter.agent_context(request.ctx.scenario)} if control_supported else {}),
            "planning_instructions": "Plan a concrete, bounded decoding change for the selected hypothesis. "
                "Use supplied source and diagnostics. Preserve weights, search width, evaluation and data as "
                "defined in the supplied task protocol. " + (
                    "Specify the expected observation and checks. If the plan requires tuning, use the task's "
                    "calibration entrypoint within its edit permissions. If the plan requires exact parent rankings "
                    "under neutral settings, supply parent_ranking_control with the parameters and user_count. "
                    "Leave it null for other checks." if control_supported else
                    "Specify affected function bodies, expected observation and checks; do not plan training changes."
                ),
        }, requested_plan(self.services, request), PlanDetails))


def register_methods(registry: MethodRegistry) -> None:
    registry.register("resolve_scope", "open", OpenScopeResolver, version="1",
                      description="Open exploration while retaining every supplied task constraint.")
    registry.register("resolve_scope", "constrained", ConstrainedScopeResolver, version="1",
                      description="Exploration with a required, explicit set of task constraints.")
    registry.register_alias("resolve_scope", "default", "open", version="2")

    registry.register("retrieve_knowledge", "paper_retrieval", PaperRetrieval, version="1",
                      description="Read supplied local .md/.txt excerpts with hashes; PDF/search retrieval is pending.")
    registry.register("retrieve_knowledge", "task_diagnostics", TaskDiagnostics, version="4",
                      description="Measured parent facts plus source-grounded Agent diagnosis; hypotheses stay separate from measurements.")
    registry.register("build_plan", "decoding_plan", DecodingPlanBuilder, version="1",
                      description="Fixed-checkpoint decoding plan grounded in task source and measured diagnostics.")
    registry.register("retrieve_knowledge", "historical_experience", HistoricalExperience, version="1",
                      description="Retrieve task-matching, non-retracted historical memories with provenance.")
    registry.set_combiner("retrieve_knowledge", combine_knowledge)
    registry.register_composite("retrieve_knowledge", "default", [
        "paper_retrieval", "task_diagnostics", "historical_experience",
    ], version="2", description="Explicit composition of three independent knowledge providers.")

    registry.register("generate_proposals", "evidence_reasoning", EvidenceReasoningGenerator, version="1",
                      description="Generate candidates through evidence-grounded structured reasoning.")
    registry.register("generate_proposals", "explicit_search", ExplicitSearchGenerator, version="2",
                      description="Seeded search over a frozen source-derived candidate space; legacy action presets remain supported.")
    registry.register("generate_proposals", "learned_generation", LearnedGenerationGenerator, version="2",
                      description="A learned proposal model guides seed mutation into new source candidates; legacy action scoring remains supported.")
    registry.register_alias("generate_proposals", "default", "evidence_reasoning", version="2")

    registry.register("select_proposal", "model_estimate", ModelEstimateSelector, version="2",
                      description="Estimate candidate suitability from supplied evidence without running probes.")
    registry.register("select_proposal", "probe_screening", ProbeScreeningSelector, version="2",
                      description="Compare isolated equal-budget probes before formal evaluation.")
    registry.register_alias("select_proposal", "default", "model_estimate", version="2")

    registry.register("build_plan", "feature_plan", FeaturePlanBuilder, version="2",
                      description="Plan train/inference-compatible feature changes.")
    registry.register("build_plan", "model_plan", ModelPlanBuilder, version="2",
                      description="Plan model shape, training and checkpoint checks.")
    registry.register("build_plan", "training_plan", TrainingPlanBuilder, version="1",
                      description="Plan training objectives, sampling, parameters, execution limits and required observations.")
    registry.register_alias("build_plan", "default", "training_plan", version="2")


def planning_requirements(method):
    method = "training_plan" if method == "default" else method
    requirements = {
        "feature_plan": (
            "Change a feature construction, representation or transformation from allowed inputs. "
            "A pure scoring-head, layer-count or loss change with unchanged features is a model/training "
            "intervention, not evidence that the feature method was exercised.",
            {"feature_definition": {
                "inputs": "Allowed input data and availability at prediction time",
                "transform": "Concrete changed feature computation or representation",
                "model_input": "Where that feature enters the actual model",
                "inference_consistency": "How training and inference apply the same definition"}}),
        "model_plan": (
            "Change model structure or computation; explain dimensions, forward/gradient participation "
            "and checkpoint round trip.", {}),
        "training_plan": (
            "Change optimization, loss, sampling or training controls; show actual runtime consumption "
            "under the supplied budget, not merely a configuration edit.", {}),
        "decoding_plan": (
            "Change decoding or ranking while preserving the fixed weights and evaluation protocol.", {}),
    }
    description, details = requirements.get(method, ("Follow the selected method's declared contract.", {}))
    return {"method": method, "required_behavior": description, "plan_changes_evidence": details,
            "instructions": "Generate candidates that exercise this method. Explain alignment in change_object "
                "and verification; compare alignment when selecting. Preserve the selected proposal when planning. "
                "Describe plan_changes_evidence inside changes where applicable; never invent a feature merely "
                "to relabel an incompatible proposal. Report unresolved alignment explicitly. Repository analysis "
                "checks this against source; metadata alone is not proof. A method mismatch is research feedback, "
                "not a new execution blocker or permission restriction."}
