"""Exercise research decision handoffs with explicitly offline evidence oracles.

These oracles make outcomes depend on the supplied controlled evidence. They
verify framework transmission, validation and downstream use; they do not claim
that a live language model follows the method instructions or improves a score.
"""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openrse.contracts import (
    AgentTaskResult, AppConfig, ArtifactBundle, EvidenceBundle, ExecutionSpec,
    ExperimentPlan, ExperimentResult, KnowledgeBundle, PlanDetails, ProposalBatch,
    ProposalSpec, ResearchContext, ResearchFeedback, ResultAnalysis, ScenarioSpec,
    ScopeSpec, Selection,
)
from openrse.evolution.interfaces import DistillInput, UpdateInput
from openrse.evolution.methods import ContextMemoryUpdater, register_methods as register_evolution
from openrse.evolution.steps import DistillExperienceStep
from openrse.methods import MethodRegistry, MethodServices
from openrse.orchestrator import ResearchOrchestrator
from openrse.proposal.interfaces import PlanInput, SelectInput
from openrse.proposal.methods import register_methods as register_proposal
from openrse.proposal.steps import BuildPlanStep, SelectProposalStep
from openrse.methods import method_prompt
from openrse.store import RunStore
from openrse.tasks.autorse.execution import resolve_execution_spec
from openrse.workflow import write_json


class EvidenceOracle:
    """A transparent test policy, never a substitute for live-model acceptance."""

    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        if task == "select_proposal":
            allowed = {proposal["proposal_id"] for proposal in payload["proposals"]}
            rows = [row for row in payload["knowledge"]["diagnostics"]
                    if row["values"]["status"] == "success"
                    and row["values"]["kind"] == "formal"
                    and row["values"]["protocol"] == "controlled-validation"
                    and row["values"]["proposal_id"] in allowed]
            assert rows, "The selector lost its supplied comparable evidence"
            best = max(rows, key=lambda row: row["values"]["auc"])
            return response_type(proposal_id=best["values"]["proposal_id"],
                rationale="Controlled formal evidence: " + best["evidence"][0]
                    + "; incompatible, probe and failed measurements excluded.")
        if task == "build_plan":
            proposal = payload["proposal"]
            return response_type(implementation_task="Implement selected proposal " + proposal["proposal_id"],
                execution={"parameters": proposal["action"]["parameters"]})
        if task == "distill_experience":
            result = payload["result"]
            status = result["analysis"]["feedback"][0]["values"]["status"]
            execution = payload["research_context"]["experiment_purpose"]["effective_execution"]
            fact = json.dumps({"experiment_id": result["experiment_id"], "kind": result["kind"],
                "metrics": result["metrics"], "checker_status": status,
                "max_optimizer_steps": execution["max_optimizer_steps"]}, sort_keys=True)
            if status == "failed":
                interpretation = "The measured mechanism criterion was not supported. Score remains a separate result."
                recommendation = "Use the measured negative mechanism observation to propose the next hypothesis."
            else:
                interpretation = "Mechanism evidence is unresolved because the checker is " + status + "."
                recommendation = "Repair or supply the checker evidence and rerun the frozen criterion."
            return response_type(fact=fact, interpretation=interpretation,
                conditions="controlled-validation; " + result["kind"] + " budget only; no causal gain established",
                recommendation=recommendation)
        raise AssertionError("Unexpected offline task: " + task)


class OracleRunner:
    """Read the exact mini-swe inbox without launching a model or tools."""

    def __init__(self, oracle):
        self.oracle = oracle

    def run(self, task):
        payload = json.loads((task.workspace / "input.json").read_text(encoding="utf-8"))
        name = ("select_proposal" if "proposals" in payload else
                "distill_experience" if "result" in payload else "build_plan")
        result = self.oracle.complete(name, payload, task.response_type)
        return AgentTaskResult(task_id=task.task_id, status="success",
            summary="Offline evidence oracle", data={"result": result.model_dump(mode="json")})


@pytest.fixture
def decision_case(tmp_path):
    run = tmp_path / "run"
    parent = run / "baseline" / "workspace"
    parent.mkdir(parents=True)
    (parent / "model.py").write_text("def score(value):\n    return value\n", encoding="utf-8")
    write_json(parent.parent / "artifacts/training.json", {"kind": "baseline", "optimizer_steps": 670})
    scenario = ScenarioSpec(task_id="controlled-source", repository=parent, adapter="hstu",
        source_mode="source", training_mode="retrain", metric="auc", direction="max",
        goal="Improve ranking using valid comparable evidence", protocol_id="controlled-validation",
        execution=ExecutionSpec(max_optimizer_steps=670),
        probe_execution=ExecutionSpec(max_optimizer_steps=20))
    config = AppConfig(scenario=scenario)
    config.methods.select_proposal = "model_estimate"
    config.methods.build_plan = "training_plan"
    config.methods.distill_experience = "reflective_summary"
    baseline = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline",
        status="success", checks_passed=True, protocol_id=scenario.protocol_id,
        metrics={"auc": .7}, artifacts=ArtifactBundle(workspace=parent))
    ctx = ResearchContext(run_dir=run, round_id="001", scenario=scenario, champion=baseline)
    oracle = EvidenceOracle()
    registry = MethodRegistry()
    register_proposal(registry)
    register_evolution(registry)
    with RunStore(run) as store:
        store.set("champion", baseline.model_dump(mode="json"))
        services = MethodServices(config=config, store=store, reasoner=oracle,
            runner=OracleRunner(oracle), adapter=SimpleNamespace(resolve_execution_spec=resolve_execution_spec))
        yield services, registry, ctx, oracle


def proposals():
    return ProposalBatch(proposals=[ProposalSpec(proposal_id=name,
        hypothesis="Test dropout " + str(dropout), change_object="training",
        expected_impact="Unmeasured", verification="Fixed validation after independent training",
        action={"parameters": {"dropout": dropout}}) for name, dropout in (("a", .05), ("b", .2))])


def controlled_knowledge(root, a, b):
    rows = [("a", a, "formal", "success", "controlled-validation"),
            ("b", b, "formal", "success", "controlled-validation"),
            ("a", 1.0, "formal", "success", "other-validation"),
            ("a", 1.0, "probe", "success", "controlled-validation"),
            ("a", 1.0, "formal", "failed", "controlled-validation")]
    diagnostics = []
    for index, (proposal_id, score, kind, status, protocol) in enumerate(rows):
        path = root / (str(index) + ".json")
        values = dict(proposal_id=proposal_id, auc=score, kind=kind, status=status, protocol=protocol)
        write_json(path, values)
        diagnostics.append(ResearchFeedback(kind="controlled_observation", summary="Synthetic offline fixture",
            evidence=[str(path)], values=values))
    return KnowledgeBundle(diagnostics=diagnostics)


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
def test_changed_comparable_evidence_changes_selection_and_reaches_real_planner(decision_case, harness):
    services, registry, ctx, oracle = decision_case
    services.config.harnesses = {"select_proposal.model_estimate": harness,
                                 "build_plan.training_plan": harness}
    candidates = proposals()
    original = candidates.model_dump(mode="json")
    selected = []
    for round_id, a, b, expected in (("001", .82, .75, "a"), ("002", .72, .84, "b")):
        current = ctx.model_copy(update={"round_id": round_id})
        knowledge = controlled_knowledge(ctx.run_dir / "controlled" / round_id, a, b)
        selection = SelectProposalStep(services, registry).run(SelectInput(current, candidates, knowledge))
        chosen = next(proposal for proposal in candidates.proposals if proposal.proposal_id == selection.proposal_id)
        details = BuildPlanStep(services, registry).run(PlanInput(current, chosen,
            ScopeSpec(task_id=ctx.scenario.task_id), knowledge, selection))
        assert selection.proposal_id == expected
        assert details.implementation_task.endswith(expected)
        assert details.execution.parameters == chosen.action["parameters"]
        assert details.execution.max_optimizer_steps == 670
        selection_payload = oracle.calls[-2][1]
        assert selection_payload["knowledge"] == knowledge.model_dump(mode="json")
        assert selection_payload["method_instructions"] == method_prompt("model_estimate")["method_instructions"]
        assert oracle.calls[-1][1]["proposal"] == chosen.model_dump(mode="json")
        selected.append(selection.proposal_id)
    assert selected == ["a", "b"] and candidates.model_dump(mode="json") == original


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
def test_selector_rejects_an_invented_candidate_before_planning(decision_case, harness):
    services, registry, ctx, _ = decision_case
    services.config.harnesses = {"select_proposal.model_estimate": harness}

    class OutOfPoolOracle(EvidenceOracle):
        def complete(self, task, payload, response_type):
            return Selection(proposal_id="not-generated", rationale="Adversarial offline response")

    oracle = OutOfPoolOracle()
    services = replace(services, reasoner=oracle, runner=OracleRunner(oracle))
    knowledge = controlled_knowledge(ctx.run_dir / "controlled", .82, .75)
    with pytest.raises(ValidationError, match="proposal_id"):
        SelectProposalStep(services, registry).run(SelectInput(ctx, proposals(), knowledge))
    assert services.store.get("step:001:select_proposal")["status"] == "failed"
    assert services.store.get("step:001:build_plan") is None


def reflection_request(services, ctx, kind, checker_status, *, archive_plan=True):
    workspace = ctx.run_dir / "rounds" / ctx.round_id / "candidate" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "model.py").write_text("def score(value):\n    return value * 2\n", encoding="utf-8")
    steps = 20 if kind == "probe" else 670
    experiment = "probe-001-0" if kind == "probe" else "exp-001"
    training = workspace.parent / "artifacts/training.json"
    write_json(training, {"kind": kind, "optimizer_steps": steps, "candidate_argv": ["python", "train.py", "--dropout", ".2"]})
    checker = workspace.parent / "research_checks/mechanism.json"
    write_json(checker, {"status": checker_status, "passed": False})
    observation = ResearchFeedback(kind="mechanism", summary="Controlled " + checker_status,
        evidence=[str(checker)], values={"status": checker_status, "passed": False})
    result = ExperimentResult(experiment_id=experiment, round_id=ctx.round_id, kind=kind,
        status="success", disposition="measured", checks_passed=True,
        protocol_id=ctx.scenario.protocol_id, metrics={"auc": .81},
        artifacts=ArtifactBundle(workspace=workspace),
        analysis_status="complete", analysis=ResultAnalysis(summary="Measured score; inspect mechanism separately",
            hypothesis_verdict="inconclusive", feedback=[observation]))
    if archive_plan:
        plan = ExperimentPlan(experiment_id=experiment, round_id=ctx.round_id, kind=kind,
            protocol_id=ctx.scenario.protocol_id, proposal=proposals().proposals[1],
            details=PlanDetails(implementation_task="Controlled candidate",
                execution=ExecutionSpec(max_optimizer_steps=steps, parameters={"dropout": .2})))
        services.store.set("execution_plan:" + experiment, plan.model_dump(mode="json"))
    return DistillInput(ctx, EvidenceBundle(result=result, process=[ResearchFeedback(kind="process",
        summary="Checker " + checker_status, evidence=[str(checker)], values={"status": checker_status})]))


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
@pytest.mark.parametrize("kind", ["probe", "formal"])
@pytest.mark.parametrize("checker_status", ["error", "unavailable", "failed"])
def test_reflection_preserves_measurement_observer_status_and_next_round_memory(
        decision_case, harness, kind, checker_status):
    services, registry, ctx, oracle = decision_case
    services.config.harnesses = {"distill_experience.reflective_summary": harness}
    request = reflection_request(services, ctx, kind, checker_status)
    original = request.evidence.model_dump(mode="json")
    distilled = DistillExperienceStep(services, registry).run(request)
    payload = oracle.calls[-1][1]
    assert payload["method_prompt"] == method_prompt("reflective_summary")["method_prompt"]
    assert payload["method_instructions"] == method_prompt("reflective_summary")["method_instructions"]
    assert payload["result"]["status"] == "success" and payload["result"]["metrics"] == {"auc": .81}
    assert payload["result"]["analysis"]["feedback"][0]["values"]["status"] == checker_status
    assert payload["process"][0]["values"]["status"] == checker_status
    facts = payload["research_context"]
    assert facts["experiment_purpose"]["kind"] == kind
    assert facts["experiment_purpose"]["effective_execution"]["max_optimizer_steps"] == (20 if kind == "probe" else 670)
    assert facts["experiment_purpose"]["formal_execution"]["max_optimizer_steps"] == 670
    observed = facts["research_execution"]["observed_execution"]["candidate"]
    assert observed["kind"] == kind and observed["experiment_id"] == request.evidence.result.experiment_id
    assert observed["metrics"] == {"auc": .81} and observed["training"]["optimizer_steps"] == (20 if kind == "probe" else 670)
    memory = distilled.memories[0]
    recorded = json.loads(memory.fact)
    assert recorded["checker_status"] == checker_status and recorded["metrics"] == {"auc": .81}
    assert ("unresolved" in memory.interpretation) == (checker_status != "failed")
    assert ("Repair" in memory.recommendation) == (checker_status != "failed")
    assert request.evidence.model_dump(mode="json") == original
    update_request = UpdateInput(ctx, request.evidence.result, request.evidence, distilled)
    receipt = ContextMemoryUpdater(services)(update_request)
    assert ContextMemoryUpdater(services)(update_request) == receipt
    next_ctx = ResearchOrchestrator(services.config, ctx.run_dir)._context(services.store, "002")
    assert next_ctx.memory_version == 1 and len(next_ctx.memories) == 1
    assert next_ctx.memories[0].memory_id == receipt.memory_ids[0]
    assert next_ctx.memories[0].fact == memory.fact
    assert next_ctx.memories[0].interpretation == memory.interpretation
    assert next_ctx.memories[0].recommendation == memory.recommendation
    assert next_ctx.memories[0].conditions == memory.conditions
    assert str(request.evidence.result.artifacts.workspace.parent / "result.json") in next_ctx.memories[0].evidence


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
def test_probe_reflection_without_archived_plan_keeps_probe_budget(decision_case, harness):
    services, registry, ctx, oracle = decision_case
    services.config.harnesses = {"distill_experience.reflective_summary": harness}
    request = reflection_request(services, ctx, "probe", "error", archive_plan=False)
    DistillExperienceStep(services, registry).run(request)
    facts = oracle.calls[-1][1]["research_context"]
    assert facts["experiment_purpose"]["kind"] == "probe"
    assert facts["experiment_purpose"]["effective_execution"]["max_optimizer_steps"] == 20
    assert facts["experiment_purpose"]["formal_execution"]["max_optimizer_steps"] == 670
