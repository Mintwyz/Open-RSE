"""Behavioral contracts: measured settlement, replay, composition and portable memory."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import pytest
from openrse.config import load_config
from openrse.contracts import (AppConfig, AgentTaskResult, ArtifactBundle, EvidenceBundle,
    ExperimentPlan, ExperimentResult, KnowledgeBundle, PlanDetails, ProposalBatch, ProposalSpec,
    ResearchContext, ScenarioSpec, ScopeSpec)
from openrse.evolution.interfaces import DistillInput, UpdateInput
from openrse.evolution.methods.virtualmle import ReflectionDistiller, MemoryUpdater
from openrse.methods import MethodServices, build_registry
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, SelectInput
from openrse.proposal.methods.recharness import (STATE, RecHarnessConfig, RecHarnessSearchPolicy,
    RoutedGenerator, GroupSelector, route, initial_state)
from openrse.proposal.methods.virtualmle import TRAJECTORY, CognitionSummary, HierarchicalMemory
from openrse.runtime.budget import BudgetExceeded
from openrse.store import RunStore

ROOT = Path(__file__).resolve().parents[1]


def proposal(name="p"):
    return ProposalSpec(proposal_id=name, hypothesis="Test a measured tuning hypothesis " + name,
        change_object="optimizer", expected_impact="Improve validation", verification="Fixed validation")


def measured(ctx, name, score, *, failed=False, parent=None):
    return ExperimentResult(experiment_id=name, round_id=ctx.round_id, kind="formal",
        status="failed" if failed else "success", checks_passed=not failed,
        protocol_id=ctx.scenario.protocol_id, metrics={} if failed else {"ndcg": score},
        parent_code_version=parent or (ctx.champion.code_version if ctx.champion else ""),
        artifacts=ArtifactBundle(workspace=ctx.run_dir / name), code_version=name + "-code")


@pytest.fixture
def setup(tmp_path):
    scenario = ScenarioSpec(task_id="test", adapter="hstu", source_mode="legacy", repository=tmp_path,
        metric="ndcg", protocol_id="fixed", direction="max")
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=scenario)
    base = measured(ctx, "baseline", .5).model_copy(update={"kind": "baseline", "round_id": "000"})
    ctx = ctx.model_copy(update={"champion": base})
    cfg = AppConfig(scenario=scenario, proposal_count=2, search_policy="recharness")
    cfg.methods.generate_proposals = "recharness_routed"
    cfg.methods.select_proposal = "recharness_group"
    cfg.methods.build_plan = "training_plan"
    cfg.budget.max_rounds = 5
    with RunStore(tmp_path) as store:
        store.set("champion", base.model_dump(mode="json"))
        yield MethodServices(cfg, store, Reply(), adapter=SimpleNamespace()), ctx


class Reply:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append(task)
        return response_type.model_validate(answer(task, payload))


def answer(task, payload):
    if task == "generate_proposals":
        return {"proposals": [proposal(str(len(payload["scope"]["constraints"]))).model_dump()]}
    if task == "virtualmle_reflection":
        return {"interpretation": "Tentative improvement", "next_action": "Retest", "limitations": "One seed",
                "evidence": payload["trial"]["evidence"]}
    if task == "virtualmle_cognition":
        return {"source_task": payload["source_task"], "source_protocol": payload["source_protocol"],
                "backbone": payload["backbone"], "rules": []}
    return PlanDetails(implementation_task="Keep the fixed protocol").model_dump()


def group(services, ctx, entries, retuning=False):
    trials = []
    for arm, score, jump, failed in entries:
        p = proposal(arm + ctx.round_id)
        plan = ExperimentPlan(experiment_id=p.proposal_id, round_id=ctx.round_id,
            protocol_id=ctx.scenario.protocol_id, parent_id=ctx.champion.experiment_id, proposal=p,
            details=PlanDetails(implementation_task="Test"))
        result = measured(ctx, p.proposal_id, score, failed=failed)
        trials.append({"plan": plan.model_dump(mode="json"), "result": result.model_dump(mode="json"),
                       "routing": {"arm_id": arm, "jump": jump}})
    valid = [r for r in trials if r["result"]["status"] == "success"]
    selected = max(valid, key=lambda r: r["result"]["metrics"]["ndcg"]) if valid else trials[0]
    services.store.set("recharness:group:" + ctx.round_id, {"round_id": ctx.round_id,
        "parent": ctx.champion.model_dump(mode="json"), "retuning": retuning, "trials": trials,
        "selected": selected["result"]["experiment_id"]})
    return ExperimentResult.model_validate(selected["result"])


def test_settlement_attributes_failures_and_is_idempotent(setup):
    services, ctx = setup
    policy = RecHarnessSearchPolicy(services)
    winner = group(services, ctx, [("a", .6, False, False), ("b", 0, False, True)])
    policy.settle_trial(ctx, winner, 1)
    state = services.store.get(STATE)
    assert services.store.get("champion")["experiment_id"] == winner.experiment_id
    assert state["posteriors"] == {"a": [1., 2.], "b": [1., 2.]}
    policy.settle_trial(ctx, winner, 1)
    assert services.store.get(STATE) == state
    assert services.store.get("champion")["metrics"]["ndcg"] == .6


@pytest.mark.parametrize("accepted", [True, False])
def test_delayed_jump_acceptance_and_rollback(setup, accepted):
    services, ctx = setup
    policy = RecHarnessSearchPolicy(services)
    winner = group(services, ctx, [("local", .51, False, False), ("jump", .45, True, False)])
    policy.settle_trial(ctx, winner, 1)
    assert services.store.get("champion")["metrics"]["ndcg"] == .51
    ctx2 = policy.prepare_round(ctx.model_copy(update={"round_id": "002"}), 2).ctx
    assert ctx2.champion.metrics["ndcg"] == .45
    winner2 = group(services, ctx2, [("local", .56 if accepted else .49, False, False)], True)
    policy.settle_trial(ctx2, winner2, 2)
    state = services.store.get(STATE)
    assert state["pending"] is None
    assert state["jump_decisions"][-1]["accepted"] is accepted
    assert services.store.get("champion")["metrics"]["ndcg"] == (.56 if accepted else .51)


def test_no_gain_failure_and_foreign_protocol_never_promote(setup):
    services, ctx = setup
    winner = group(services, ctx, [("a", .49, False, False), ("b", 0, False, True)])
    policy = RecHarnessSearchPolicy(services)
    with pytest.raises(ValueError, match="differs"):
        policy.settle_trial(ctx, winner.model_copy(update={"protocol_id": "other"}), 1)
    policy.settle_trial(ctx, winner, 1)
    assert services.store.get("champion")["metrics"]["ndcg"] == .5


def test_settlement_publication_is_atomic_and_retryable(setup, monkeypatch):
    services, ctx = setup
    result = group(services, ctx, [("a", .6, False, False), ("b", .55, False, False)])
    original = RunStore.set
    def fail_state(self, key, value):
        if key == STATE:
            raise OSError("Simulated publication interruption")
        return original(self, key, value)
    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "set", fail_state)
        with pytest.raises(OSError):
            RecHarnessSearchPolicy(services).settle_trial(ctx, result, 1)
    assert services.store.get("champion")["metrics"]["ndcg"] == .5
    assert services.store.get(STATE) is None
    RecHarnessSearchPolicy(services).settle_trial(ctx, result, 1)
    assert services.store.get("champion")["metrics"]["ndcg"] == .6


def test_stagnation_jump_gate_has_retuning_room(setup):
    services, ctx = setup
    services.config.method_configs["recharness"] = {"arms": [
        {"arm_id": "a", "instruction": "Train"}, {"arm_id": "b", "instruction": "Regularize"},
        {"arm_id": "jump", "instruction": "Structure", "jump": True, "domain": "model"}]}
    state = initial_state(ctx)
    assert not route(services.config, state, "001")["jump_open"]
    state["score_history"] = [.5, .5, .5]
    assert route(services.config, state, "003")["jump_open"]
    assert not route(services.config, state, "005")["jump_open"]
    assert route(services.config, state, "003") == route(services.config, state, "003")


def test_learned_posterior_changes_the_selected_direction_subset(setup):
    services, ctx = setup
    cfg = load_config(ROOT / "configs/tasks/hstu_recharness.yaml")
    state = initial_state(ctx)
    state["posteriors"] = {"optimization": [1000., 1.], "regularization": [1., 1000.], "objective": [1000., 1.]}
    assert set(route(cfg, state, "002")["arms"]) == {"optimization", "objective"}
    state["posteriors"] = {"optimization": [1., 1000.], "regularization": [1000., 1.], "objective": [1000., 1.]}
    assert set(route(cfg, state, "002")["arms"]) == {"regularization", "objective"}


def test_group_authorization_plan_reuse_and_resource_guard(setup, monkeypatch):
    services, ctx = setup
    from openrse.proposal.methods.recharness import BuildPlanStep
    monkeypatch.setattr(BuildPlanStep, "run", lambda self, req, **kw: PlanDetails(implementation_task="Test"))
    seen = []
    policy = RecHarnessSearchPolicy(services)
    def execute(plan, parent):
        assert policy.allow_subexperiment(plan, parent)
        assert not policy.allow_subexperiment(plan.model_copy(update={"parent_id": "other"}), parent)
        seen.append(plan)
        return measured(parent, plan.experiment_id, .5 + .01 * len(seen))
    services = replace(services, run_experiment=execute)
    batch = RoutedGenerator(services)(GenerateInput(ctx, ScopeSpec(task_id="test"), KnowledgeBundle(), 2))
    selected = GroupSelector(services)(SelectInput(ctx, batch, KnowledgeBundle()))
    assert len(seen) == 2
    saved = services.store.get(f"selected_formal_plan:{ctx.round_id}:{selected.proposal_id}")
    assert saved == seen[-1].model_dump(mode="json")
    assert services.store.get("recharness:group:001")["selected"] == seen[-1].experiment_id
    monkeypatch.setattr(BuildPlanStep, "run", lambda self, req, **kw:
        PlanDetails(implementation_task="Bad", execution={"training_user_limit": 5}))
    with pytest.raises(ValueError, match="resource budget"):
        GroupSelector(services)(SelectInput(ctx, batch, KnowledgeBundle()))


def test_public_configs_mixing_and_invalid_parameters():
    registry = build_registry()
    cfg = load_config(ROOT / "configs/tasks/hstu_recharness.yaml")
    vm = load_config(ROOT / "configs/tasks/hstu_virtualmle.yaml")
    cfg.methods.retrieve_knowledge = vm.methods.retrieve_knowledge
    cfg.methods.distill_experience = vm.methods.distill_experience
    cfg.methods.apply_update = vm.methods.apply_update
    cfg.harnesses.pop("retrieve_knowledge.task_diagnostics")
    cfg.harnesses.pop("distill_experience.reflective_summary")
    cfg.harnesses.update({k: v for k, v in vm.harnesses.items() if "virtualmle" in k})
    cfg.method_configs.update(vm.method_configs)
    assert registry.selected(cfg)
    cfg.method_configs["unselected"] = {}
    with pytest.raises(ValueError, match="Unrecognized or unselected"):
        registry.selected(cfg)
    with pytest.raises(ValueError):
        RecHarnessConfig(retune_rounds=0)
    with pytest.raises(ValueError):
        RecHarnessConfig(arms=[{"arm_id": "a", "instruction": "x"}] * 2)


def test_model_direction_requires_a_model_planner_and_typed_memory_needs_consumer():
    cfg = load_config(ROOT / "configs/tasks/hstu_recharness.yaml")
    cfg.method_configs["recharness"]["arms"] = [
        {"arm_id": "a", "instruction": "Tune"}, {"arm_id": "b", "instruction": "Tune"},
        {"arm_id": "jump", "instruction": "Structure", "domain": "model", "jump": True}]
    with pytest.raises(ValueError, match="Model directions"):
        build_registry().selected(cfg)
    cfg.methods.build_plan = "model_plan"
    cfg.harnesses.pop("build_plan.training_plan")
    assert build_registry().selected(cfg)
    vm = load_config(ROOT / "configs/tasks/hstu_virtualmle.yaml")
    vm.methods.apply_update = "context_memory"
    with pytest.raises(ValueError, match="consumer"):
        build_registry().selected(vm)


def attributed(services, ctx):
    result = measured(ctx, "trial", .6)
    plan = ExperimentPlan(experiment_id="trial", round_id=ctx.round_id, proposal=proposal(),
        protocol_id=ctx.scenario.protocol_id, details=PlanDetails(implementation_task="Test"))
    services.store.set("execution_plan:trial", plan.model_dump(mode="json"))
    return result


def test_memory_publishes_grounded_portable_summary_and_filters_context(setup, tmp_path):
    services, ctx = setup
    services.config.method_configs["virtualmle"] = {"backbone": "transformer", "context_tags": ["sequential"]}
    services.config.budget.max_rounds = 1
    result = attributed(services, ctx)
    evidence = EvidenceBundle(result=result)
    experience = ReflectionDistiller(services)(DistillInput(ctx, evidence))
    req = UpdateInput(ctx, result, evidence, experience)
    receipt = MemoryUpdater(services)(req)
    assert MemoryUpdater(services)(req) == receipt
    assert len(services.store.get(TRAJECTORY)) == 1
    assert services.reasoner.calls == ["virtualmle_reflection", "virtualmle_cognition"]
    path = tmp_path / "prior.json"
    path.write_text(json.dumps({"source_task": "different-task", "source_protocol": "other-protocol",
        "backbone": "transformer", "rules": [{"statement": "Tentative lesson", "conditions": ["sequential"],
            "counterexample": "Needs retest", "evidence": ["result:previous"]}]}), encoding="utf-8")
    services.config.method_configs["virtualmle"]["long_memory_paths"] = [str(path)]
    bundle = HierarchicalMemory(services)(KnowledgeInput(ctx, ScopeSpec(task_id="test")))
    assert any(row.kind == "virtualmle_long_memory" for row in bundle.diagnostics)
    services.config.method_configs["virtualmle"]["context_tags"] = ["other"]
    assert not any(row.kind == "virtualmle_long_memory" for row in
        HierarchicalMemory(services)(KnowledgeInput(ctx, ScopeSpec(task_id="test"))).diagnostics)
    changed = copy.deepcopy(experience)
    changed.insights[0].content["validation_metrics"] = {"ndcg": 1.0}
    services.store.set("virtualmle:receipt:trial", None)
    with pytest.raises(ValueError, match="altered"):
        MemoryUpdater(services)(replace(req, experience=changed))


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
@pytest.mark.parametrize("method", ["recharness_routed", "recharness_group", "virtualmle_memory", "virtualmle_reflection"])
def test_llm_methods_call_both_registered_harnesses(setup, monkeypatch, harness, method):
    services, ctx = setup
    registry = build_registry()
    calls = []
    class Runner:
        def run(self, request):
            calls.append(request.role)
            packet = json.loads((request.workspace / "input.json").read_text(encoding="utf-8"))
            task = request.goal.split("Perform ", 1)[1].split(".", 1)[0]
            return AgentTaskResult(task_id=request.task_id, status="success", data={"result": answer(task, packet)})
    services = replace(services, runner=Runner())
    step = {"recharness_routed": "generate_proposals", "recharness_group": "select_proposal",
            "virtualmle_memory": "retrieve_knowledge", "virtualmle_reflection": "distill_experience"}[method]
    services.config.harnesses = {f"{step}.{method}": harness}
    if method == "recharness_routed":
        request = GenerateInput(ctx, ScopeSpec(task_id="test"), KnowledgeBundle(), 2)
    elif method == "recharness_group":
        from openrse.proposal.methods.recharness import BuildPlanStep
        monkeypatch.setattr(BuildPlanStep, "run", lambda self, req, **kw:
            self.services.reasoner.complete("plan", {}, PlanDetails))
        batch = RoutedGenerator(services)(GenerateInput(ctx, ScopeSpec(task_id="test"), KnowledgeBundle(), 2))
        request = SelectInput(ctx, batch, KnowledgeBundle())
        services = replace(services, run_experiment=lambda plan, parent: measured(parent, plan.experiment_id, .6))
    elif method == "virtualmle_memory":
        from openrse.proposal.methods.knowledge import TaskDiagnostics
        def diagnosis(self, request):
            self.reasoner.complete("plan", {}, PlanDetails)
            return KnowledgeBundle()
        monkeypatch.setattr(TaskDiagnostics, "retrieve", diagnosis)
        request = KnowledgeInput(ctx, ScopeSpec(task_id="test"))
    else:
        request = DistillInput(ctx, EvidenceBundle(result=attributed(services, ctx)))
    result = registry.bind(registry.resolve(step, method), services, lambda value: value)(request)
    assert result is not None
    assert calls if harness == "mini_swe" else services.reasoner.calls


@pytest.mark.parametrize("failure", [RuntimeError("reflection API failed"), BudgetExceeded("reflection budget exhausted")])
def test_controller_keeps_measured_champion_when_evolution_fails(setup, monkeypatch, failure):
    from openrse import orchestrator as module
    from openrse.runtime.budget import budget_session
    services, ctx = setup
    config = services.config.model_copy(deep=True)
    config.scenario.adapter = "test-adapter"
    class Execution:
        def __init__(self, services, registry):
            self.services = services
        def run(self, plan, baseline_ctx):
            return ctx.champion
    class Evolution:
        def __init__(self, services, registry):
            self.services = services
        def run(self, result, request):
            # The assertion runs from the actual controller's fallible evolution phase.
            assert self.services.store.get("champion")["metrics"]["ndcg"] == .6
            raise failure
    def trial(self, store, ledger, proposal_module, execution_module, request, **kwargs):
        return group(services, request, [("a", .6, False, False), ("b", .55, False, False)])
    monkeypatch.setattr(module, "ExecutionModule", Execution)
    monkeypatch.setattr(module, "ProposalModule", lambda services, registry: None)
    monkeypatch.setattr(module, "EvolutionModule", Evolution)
    monkeypatch.setattr(module.ResearchOrchestrator, "_research_trial", trial)
    monkeypatch.setattr(module.ResearchOrchestrator, "_publish", lambda self, store, reason:
        {"reason": reason, "champion": store.get("champion")})
    controller = module.ResearchOrchestrator(config, ctx.run_dir)
    with budget_session(services.store, config.budget) as ledger:
        result = controller._run(services.store, ledger, [], {}, SimpleNamespace())
    assert result["champion"]["metrics"]["ndcg"] == .6
    assert result["reason"] in {"evolution_failed", "budget_exhausted"}
