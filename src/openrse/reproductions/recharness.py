"""RecHarness core mechanisms (arXiv:2607.29241, equations 9--17).

Groups run serially on one GPU. Every candidate is a formal trial under the
same parent and budget. Invalid trials receive failure credit; advantages are
computed over valid trials only, rather than inventing a validation score for
a crash. Structural jumps receive delayed credit after their retuning window.
"""
from dataclasses import replace
import math
import random

from openrse.contracts import (CapabilityUpdate, ExperimentPlan, ExperimentResult,
                              ProposalBatch, ScopeSpec, Selection, UpdateReceipt)
from openrse.workflow import write_json


STATE = "recharness:state"


def utility(result, scenario):
    value = result.metrics[scenario.metric]
    return value if scenario.direction == "max" else -value


def valid(result, ctx):
    value = result.metrics.get(ctx.scenario.metric)
    return (result.kind == "formal" and result.status == "success" and result.checks_passed
            and result.protocol_id == ctx.scenario.protocol_id
            and value is not None and math.isfinite(value)
            and result.parent_code_version == ctx.champion.code_version)


def initial_state(ctx):
    return {"posteriors": {}, "score_history": [utility(ctx.champion, ctx.scenario)],
            "processed_groups": [], "pending": None, "skill": [], "jump_decisions": []}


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
        from openrse.proposal.methods.generation import EvidenceReasoningGenerator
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


class GroupSelector:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        from openrse.methods import build_registry
        from openrse.proposal.interfaces import PlanInput
        from openrse.proposal.steps import BuildPlanStep
        from openrse.runtime.budget import BudgetExceeded
        from openrse.execution.interfaces import FrameworkFailure
        ctx, store, config = request.ctx, self.services.store, self.services.config
        if not ctx.champion or self.services.run_experiment is None:
            raise ValueError("RecHarness needs a measured parent and the shared execution service")
        decision = store.get(f"recharness:route:{ctx.round_id}")
        if not decision or [p.metadata.get("arm_id") for p in request.proposals.proposals] != decision["arms"]:
            raise ValueError("Candidate arms differ from the frozen pre-generation route")
        arms = {arm.arm_id: arm for arm in config.recharness.arms}
        planner = BuildPlanStep(self.services, build_registry())
        results, plans = [], []
        for proposal in request.proposals.proposals:
            arm = arms[proposal.metadata["arm_id"]]
            if proposal.metadata != {"paper": "recharness", "arm_id": arm.arm_id,
                                     "group_id": ctx.round_id, "jump": arm.jump}:
                raise ValueError("Candidate routing provenance differs from its configured arm")
            experiment = proposal.proposal_id
            scope = arm_scope(ctx, arm)
            details = planner.run(PlanInput(ctx, proposal, scope, request.knowledge),
                                  scope_id=f"{experiment}:plan")
            # Freeze resource limits across the group; runtime parameters remain
            # the intervention. Missing limits inherit the common scenario.
            limits = {key: value for key, value in config.scenario.execution.model_dump().items()
                      if key not in {"parameters", "entrypoint"} and value is not None}
            for key, value in limits.items():
                proposed = getattr(details.execution, key)
                if proposed is not None and proposed != value:
                    raise ValueError(f"Grouped trial changed the shared {key} budget")
            details = details.model_copy(update={"execution": details.execution.model_copy(update=limits)})
            plan = ExperimentPlan(experiment_id=experiment, round_id=ctx.round_id,
                parent_id=ctx.champion.experiment_id, protocol_id=ctx.scenario.protocol_id,
                proposal=proposal, details=details, constraints=scope.constraints)
            result = self.services.run_experiment(plan, ctx)
            if (result.experiment_id, result.round_id, result.kind, result.protocol_id) != (
                    plan.experiment_id, plan.round_id, plan.kind, plan.protocol_id):
                raise ValueError("Grouped execution returned a result for a different experiment")
            if result.disposition in {"budget_exhausted", "cancelled"}:
                raise BudgetExceeded(result.error or result.disposition,
                                     scope="cancelled" if result.disposition == "cancelled" else "task")
            if result.disposition == "framework_error":
                raise FrameworkFailure({"message": result.error or "Grouped trial framework failure"})
            plans.append(plan)
            results.append(result)
        measured = [i for i, result in enumerate(results) if valid(result, ctx)]
        best = max(measured, key=lambda i: utility(results[i], ctx.scenario)) if measured else 0
        group = {"round_id": ctx.round_id, "parent": ctx.champion.model_dump(mode="json"),
                 "trials": [{"plan": plan.model_dump(mode="json"), "result": result.model_dump(mode="json")}
                            for plan, result in zip(plans, results)],
                 "selected": results[best].experiment_id, "retuning": decision["retuning"]}
        store.put_once(f"recharness:group:{ctx.round_id}", group)
        if store.get(f"recharness:group:{ctx.round_id}") != group:
            raise ValueError("RecHarness measured group changed on replay")
        write_json(ctx.run_dir / "rounds" / ctx.round_id / "recharness-group.json", group)
        return Selection(proposal_id=plans[best].proposal.proposal_id,
            measured_experiment_id=results[best].experiment_id,
            rationale=f"Best of {len(measured)} valid equal-budget formal trials; failed groups retain failure evidence.")


def update_state(state, group, ctx, settings):
    """Pure transition; the caller publishes it with the framework's staged update."""
    import copy
    state = copy.deepcopy(state)
    if group["round_id"] in state["processed_groups"]:
        return state
    trials = [(row["plan"]["proposal"]["metadata"], ExperimentResult.model_validate(row["result"]))
              for row in group["trials"]]
    good = [utility(result, ctx.scenario) for _, result in trials if valid(result, ctx)]
    mean = sum(good) / len(good) if good else 0.
    std = math.sqrt(sum((value - mean)**2 for value in good) / len(good)) if good else 0.
    parent = utility(ctx.champion, ctx.scenario)
    feedback = []
    for meta, result in trials:
        ok = valid(result, ctx)
        advantage = (utility(result, ctx.scenario) - mean) / (std + 1e-8) if ok else None
        reward = int(ok and advantage > 0 and utility(result, ctx.scenario) >= parent)
        deferred = meta["jump"] and ok
        if not deferred:
            posterior = state["posteriors"].setdefault(meta["arm_id"], [1., 1.])
            posterior[0 if reward else 1] += 1
        feedback.append({"experiment_id": result.experiment_id, "arm_id": meta["arm_id"],
                         "valid": ok, "advantage": advantage, "reward": reward,
                         "credit": "deferred" if deferred else "immediate"})
    pending = state["pending"]
    promotion = None
    if pending:
        best = ExperimentResult.model_validate(pending["best"])
        for _, result in trials:
            if valid(result, ctx) and utility(result, ctx.scenario) > utility(best, ctx.scenario):
                best = result
        pending["best"] = best.model_dump(mode="json")
        pending["remaining"] -= 1
        if pending["remaining"] == 0:
            accepted = utility(best, ctx.scenario) - pending["base_utility"] > settings.jump_margin
            posterior = state["posteriors"].setdefault(pending["arm_id"], [1., 1.])
            posterior[0 if accepted else 1] += 1
            state["jump_decisions"].append({**pending, "accepted": accepted, "round_id": ctx.round_id})
            state["pending"] = None
            if accepted:
                promotion = best
    elif not group["retuning"]:
        local = [result for meta, result in trials if not meta["jump"] and valid(result, ctx)]
        if local:
            promotion = max(local, key=lambda result: utility(result, ctx.scenario))
        jumps = [(meta, result) for meta, result in trials if meta["jump"] and valid(result, ctx)]
        if jumps:
            meta, best = max(jumps, key=lambda item: utility(item[1], ctx.scenario))
            state["pending"] = {"arm_id": meta["arm_id"], "best": best.model_dump(mode="json"),
                "base_utility": max(state["score_history"][-1],
                    utility(promotion, ctx.scenario) if promotion else parent),
                "remaining": settings.retune_rounds, "started": ctx.round_id}
    state["score_history"].append(max(state["score_history"][-1],
        utility(promotion, ctx.scenario) if promotion else state["score_history"][-1]))
    state["promotion"] = promotion.model_dump(mode="json") if promotion else None
    state["processed_groups"].append(group["round_id"])
    state["last_feedback"] = feedback
    return state


class BanditFeedback:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        from openrse.evolution.methods.updates import ContextMemoryUpdater
        store, ctx = self.services.store, request.ctx
        key = f"recharness:receipt:{ctx.round_id}"
        if store.get(key):
            return UpdateReceipt.model_validate(store.get(key))
        group = store.get(f"recharness:group:{ctx.round_id}")
        if not group or group["selected"] != request.result.experiment_id:
            raise ValueError("Bandit feedback requires its complete, attributed measured group")
        state = update_state(store.get(STATE) or initial_state(ctx), group, ctx,
                             self.services.config.recharness)
        if state.get("promotion"):
            store.update_champion(state["promotion"], ctx.scenario.direction,
                                  ctx.scenario.metric, ctx.scenario.protocol_id)
        state["skill"] = [*state["skill"], {"round": ctx.round_id,
            "lessons": request.experience.model_dump(mode="json"), "trials": state["last_feedback"],
            "digests": [{"arm": row["plan"]["proposal"]["metadata"]["arm_id"],
                "hypothesis": row["plan"]["proposal"]["hypothesis"],
                "status": row["result"]["status"], "validation_metrics": row["result"]["metrics"],
                "error": row["result"].get("error")} for row in group["trials"]]}][-8:]
        receipt = ContextMemoryUpdater(self.services)(request)
        path = ctx.run_dir / "policies" / request.result.experiment_id / "recharness.json"
        write_json(path, state)
        store.set(STATE, state)
        receipt.updates.append(CapabilityUpdate(target="recharness", version=ctx.round_id, artifacts={"state": path}))
        store.set(key, receipt.model_dump(mode="json"))
        return receipt


def research_parent(store, global_parent):
    """A provisional branch may be weaker; the global champion is never replaced."""
    state = store.get(STATE, {})
    pending = state.get("pending")
    return ExperimentResult.model_validate(pending["best"]) if pending else global_parent


class GroupEvidence:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        from openrse.contracts import ResearchFeedback
        from openrse.evolution.methods.evidence import DefaultEvidenceComposition
        bundle = DefaultEvidenceComposition(self.services)(request)
        group = self.services.store.get(f"recharness:group:{request.ctx.round_id}")
        if not group:
            raise ValueError("RecHarness reflection requires the complete measured group")
        bundle.result_feedback.append(ResearchFeedback(kind="result", summary="Shared-parent trial group",
            evidence=["result:" + row["result"]["experiment_id"] for row in group["trials"]], values=group))
        return bundle
