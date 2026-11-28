from pathlib import Path

import pytest

from openrse.contracts import (
    AppConfig,
    ArtifactBundle,
    CapabilityUpdate,
    DistilledExperience,
    EvidenceBundle,
    ExperimentResult,
    MemoryDraft,
    ResearchContext,
    ResearchInsight,
    ScenarioSpec,
    UpdateReceipt,
)
from openrse.evolution.flow import EvolutionModule
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.evolution.methods import (
    ContextMemoryUpdater,
    ResultAndProcessEvidence,
    register_methods,
)
from openrse.evolution.steps import DistillExperienceStep
from openrse.methods import MethodRegistry, MethodServices
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore


class MemoryReasoner:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        assert task == "distill_experience"
        return response_type(
            fact=f"Measured {payload['result']['experiment_id']}",
            interpretation="A task-specific observation.",
            recommendation="Verify this effect in the next experiment.",
            conditions="Same protocol only.",
        )


@pytest.fixture
def evolution(tmp_path):
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=config.scenario)
    result = ExperimentResult(
        experiment_id="exp001", round_id="001", kind="formal", status="success",
        protocol_id=config.scenario.protocol_id, checks_passed=True, metrics={"mse": 0.25},
        artifacts=ArtifactBundle(workspace=tmp_path / "workspace"),
    )
    with RunStore(ctx.run_dir) as store:
        reasoner = MemoryReasoner()
        services = MethodServices(config=config, store=store, reasoner=reasoner)
        registry = MethodRegistry()
        register_methods(registry)
        yield services, registry, ctx, result


@pytest.mark.parametrize("overall", ["error", "unavailable"])
def test_observation_overall_status_survives_facts_process_and_reflection(evolution, overall):
    from openrse.contracts import ExecutionAttempt, ResearchFeedback, ResultAnalysis
    from openrse.evolution.methods import (FactsOnlyDistiller, ProcessFeedbackEvidence,
        ReflectiveSummaryDistiller, ReusableMethodsDistiller, ResultFeedbackEvidence)
    from dataclasses import replace

    services, _, ctx, result = evolution
    criterion = "The first sparse update uses lr=0.2"
    observed = ResearchFeedback(kind="mechanism", summary="Parent control could not be measured",
        evidence=["mechanism/receipt.json"], values={"name": "sparse_lr", "status": overall,
            "passed": None, "criterion": criterion, "records": [
                {"control": "candidate", "status": "passed", "passed": True},
                {"control": "parent_control", "status": overall, "passed": None}]})
    result.attempts = [ExecutionAttempt(number=1, stage="evaluate", outcome="measured", code_version="candidate",
        workspace=result.artifacts.workspace, evidence={"training": {"mechanism_checks": [observed.model_dump(mode="json")]},
            "method_alignment": {"method": "feature_plan", "status": "mismatch"}})]
    # A later interpretation cannot replace the primary observation receipt.
    result.analysis = ResultAnalysis(summary="A speculative analysis", feedback=[observed.model_copy(update={
        "values": {"name": "sparse_lr", "status": "passed", "passed": True}})])
    original = result.model_dump(mode="json")
    evidence = ResultFeedbackEvidence(services)(EvidenceInput(ctx, result))
    process = ProcessFeedbackEvidence(services)(EvidenceInput(ctx, result))
    facts = FactsOnlyDistiller(services)(DistillInput(ctx, evidence)).insights[0].content
    summary = facts["check_summary"]
    assert facts["status"] == "success" and facts["metrics"] == {"mse": 0.25}
    assert summary["basic_checks_passed"] is True
    assert summary == evidence.result_feedback[0].values["check_summary"]
    assert summary["observations"] == [{"kind": "mechanism", "name": "sparse_lr", "status": overall,
        "criterion": criterion, "evidence": ["mechanism/receipt.json"], "controls": [
            {"control": "candidate", "status": "passed"}, {"control": "parent_control", "status": overall}]}]
    assert any(row.values.get("source") == "research_observation" and row.values["status"] == overall
               for row in process.process)
    ReflectiveSummaryDistiller(services)(DistillInput(ctx, evidence))
    task, payload = services.reasoner.calls[0]
    assert task == "distill_experience" and payload["check_summary"] == summary
    assert "new plan/check version" in payload["method_instructions"]
    seen = []
    class Reuse:
        def complete(self, task, payload, response_type):
            seen.append(payload)
            return ResearchInsight(kind="reusable_method", content={"procedure": "Use a new peak criterion next time"},
                                   conditions="Future experiment only")
    ReusableMethodsDistiller(replace(services, reasoner=Reuse()))(DistillInput(ctx, evidence))
    assert seen[0]["check_summary"] == summary
    assert "old experiment" in seen[0]["instruction"] and "new plan/check version" in seen[0]["instruction"]
    assert result.model_dump(mode="json") == original
    assert len(services.reasoner.calls) == 1


def test_failed_composition_leaves_previous_capabilities_and_keeps_billing(evolution):
    from openrse.runtime.budget import BudgetLedger

    services, registry, ctx, result = evolution
    store = services.store
    ledger = BudgetLedger(store)
    store.set("capabilities", {"old": {"version": "prior"}})
    services.config.methods.apply_update = ["context_memory", "failing_update"]

    def failing(shared):
        def apply(request):
            shared.store.set("unpublished", "draft")
            assert shared.store.get("memory_version") == 1
            request_id = ledger.begin_provider("external_updater")
            ledger.end_provider(request_id, None, 4, "returned")
            raise ValueError("failed after the provider returned")
        return apply

    registry.register("apply_update", "failing_update", failing)
    with pytest.raises(ValueError, match="failed after"):
        EvolutionModule(services, registry).run(result, ctx)
    assert store.get("memory_version", 0) == 0 and not store.memories()
    assert store.get("unpublished") is None and store.get("capabilities") == {"old": {"version": "prior"}}
    assert store.get("step:001:apply_update")["status"] == "failed"
    assert ledger.snapshot()["calls"] == 1 and ledger.snapshot()["tokens"] == 4


def test_factual_distillation_uses_its_own_schema(evolution):
    services, registry, ctx, result = evolution
    services.config.methods.distill_experience = "facts"
    registry.register("distill_experience", "facts", lambda _: lambda request: {
        "insights": [{
            "kind": "measurement", "content": {"mse": request.evidence.result.metrics["mse"]},
            "evidence": ["result.json"],
        }],
    })

    distilled = DistillExperienceStep(services, registry).run(
        DistillInput(ctx=ctx, evidence=EvidenceBundle(result=result))
    )

    assert distilled.memories == []
    assert distilled.insights[0].content == {"mse": 0.25}
    assert services.reasoner.calls == []
    assert services.store.get("step:001:distill_experience")["status"] == "success"


def test_custom_capability_update_runs_and_resumes_without_memory(evolution):
    services, registry, ctx, result = evolution
    services.config.methods.distill_experience = "facts"
    services.config.methods.apply_update = "prior"
    registry.register("distill_experience", "facts", lambda _: lambda request: DistilledExperience(
        insights=[ResearchInsight(kind="measurement", content=dict(request.evidence.result.metrics))]
    ))
    calls = []

    def updater_factory(shared):
        def apply(request):
            calls.append(request)
            shared.store.set("statistical_prior", request.experience.insights[0].content)
            return UpdateReceipt(
                after_version=request.ctx.memory_version,
                updates=[CapabilityUpdate(target="statistical_prior", version="prior-v1")],
            )
        return apply

    registry.register("apply_update", "prior", updater_factory)
    flow = EvolutionModule(services, registry)
    first = flow.run(result, ctx)
    resumed = flow.run(result, ctx)

    assert first == resumed
    assert len(calls) == 1
    assert calls[0].evidence.result == result
    assert first.memory_ids == []
    assert [(item.target, item.version) for item in first.updates] == [("statistical_prior", "prior-v1")]
    assert services.store.get("statistical_prior") == {"mse": 0.25}
    assert services.store.get("memory_version", 0) == 0
    assert services.store.memories() == []
    assert (ctx.run_dir / "rounds" / ctx.round_id / "evolution.json").is_file()
    next_ctx = ResearchOrchestrator(services.config, ctx.run_dir, registry=registry)._context(services.store, "002")
    assert next_ctx.capabilities["statistical_prior"].version == "prior-v1"
    assert next_ctx.memory_version == 0


def test_default_updater_rejects_unsupported_insights_before_writing(evolution):
    services, _, ctx, result = evolution
    experience = DistilledExperience(
        memories=[MemoryDraft(fact="Measured", interpretation="One run", recommendation="Check", conditions="Task")],
        insights=[ResearchInsight(kind="statistic", content={"count": 1})],
    )

    with pytest.raises(NotImplementedError, match="does not support insights"):
        ContextMemoryUpdater(services)(UpdateInput(
            ctx=ctx, result=result, evidence=EvidenceBundle(result=result), experience=experience,
        ))

    assert services.store.memories() == []
    assert services.store.get("memory_version", 0) == 0
    assert not [event for event in services.store.events() if event["kind"] == "memory_updated"]


def test_default_evidence_preserves_result_and_bounded_process_provenance(evolution):
    services, _, ctx, result = evolution
    services.store.record_step("other-round", "run_training", "failed", {"error_type": "OtherError"})
    services.store.record_step(ctx.round_id, "analyze_repository", "success")
    for index in range(25):
        services.store.record_step(ctx.round_id, "run_training", "failed", {
            "error_type": "RuntimeError", "scope_id": f"probe-{index}",
        })
    services.store.record_step(ctx.round_id, "evaluate", "skipped", {"scope_id": "exp001"})

    evidence = ResultAndProcessEvidence(services)(EvidenceInput(ctx=ctx, result=result))

    assert evidence.result == result
    assert len(evidence.process) == 20
    assert evidence.process[-1].values == {
        "step": "evaluate", "status": "skipped", "scope_id": "exp001", "error_type": None,
    }
    assert evidence.process[0].values["scope_id"] == "probe-6"
    assert evidence.process[0].values["error_type"] == "RuntimeError"
    events = {event["sequence"]: event for event in services.store.events()}
    for feedback in evidence.process:
        source, sequence = feedback.evidence[0].split("#event-")
        assert Path(source) == services.store.path
        event = events[int(sequence)]
        assert event["details"]["round_id"] == ctx.round_id
        assert event["details"]["status"] in {"failed", "skipped"}


def test_composite_memories_are_applied_once_with_stable_ids(evolution):
    services, registry, ctx, result = evolution
    services.config.methods.distill_experience = "combined"

    def combined_factory(shared):
        def combine(request):
            outputs = [
                DistilledExperience(memories=[MemoryDraft(
                    fact=f"Fact from method {index}", interpretation="One experiment",
                    recommendation="Verify", conditions="Same task",
                )])
                for index in (1, 2)
            ]
            return DistilledExperience(memories=[memory for output in outputs for memory in output.memories])
        return combine

    registry.register("distill_experience", "combined", combined_factory)
    flow = EvolutionModule(services, registry)
    update = flow.run(result, ctx)
    repeated = flow.run(result, ctx)
    # The updater also remains idempotent if invoked outside its cached step.
    stored = services.store.get("step:001:distill_experience")["output"]
    direct = ContextMemoryUpdater(services)(UpdateInput(
        ctx=ctx, result=result, evidence=EvidenceBundle(result=result),
        experience=DistilledExperience.model_validate(stored),
    ))

    assert update == repeated
    assert update.memory_ids == direct.memory_ids == ["memory-exp001", "memory-exp001-2"]
    assert update.after_version == direct.after_version == 1
    assert len(services.store.memories()) == 2
    assert [record["fact"] for record in services.store.memories()] == [
        "Fact from method 1", "Fact from method 2",
    ]
    assert len([event for event in services.store.events() if event["kind"] == "memory_updated"]) == 1
