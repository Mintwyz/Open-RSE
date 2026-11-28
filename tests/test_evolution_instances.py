"""Each workflow example is independently callable, composed only when explicit."""

import pytest

from openrse.contracts import (
    AppConfig,
    ArtifactBundle,
    CapabilityUpdate,
    DistilledExperience,
    EvidenceBundle,
    ExperimentResult,
    MemoryDraft,
    ResearchInsight,
    ResearchContext,
    ScenarioSpec,
    UpdateReceipt,
)
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.evolution.flow import EvolutionModule
from openrse.evolution.methods import (
    DefaultEvidenceComposition,
    FactsOnlyDistiller,
    ProcessFeedbackEvidence,
    ReflectiveSummaryDistiller,
    ResearchModelUpdater,
    ResearchToolsUpdater,
    ResultFeedbackEvidence,
    ReusableMethodsDistiller,
    SelectionStatisticsUpdater,
    combine_updates,
    register_methods,
)
from openrse.evolution.steps import ApplyUpdateStep, DistillExperienceStep, SelectEvidenceStep
from openrse.methods import MethodRegistry, MethodServices
from openrse.store import RunStore


class ReflectiveReasoner:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload, response_type))
        if response_type is ResearchInsight:
            return ResearchInsight(kind="reusable_method", conditions="Same protocol",
                                   content={"procedure":"Repeat under the fixed budget"})
        return response_type(
            fact="The measured MSE was 0.4.", interpretation="One task-specific observation.",
            recommendation="Repeat before generalizing.", conditions="Same protocol.",
        )


@pytest.fixture
def sample(tmp_path):
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=config.scenario)
    result = ExperimentResult(
        experiment_id="exp-001", round_id=ctx.round_id, kind="formal", status="success",
        protocol_id=config.scenario.protocol_id, checks_passed=True, metrics={"mse": 0.4},
        artifacts=ArtifactBundle(workspace=ctx.run_dir / "experiments" / "exp-001" / "workspace"),
    )
    with RunStore(ctx.run_dir) as store:
        store.record_step(ctx.round_id, "run_training", "failed", {
            "scope_id": "probe-001", "error_type": "TimeoutError",
        })
        services = MethodServices(config=config, store=store, reasoner=ReflectiveReasoner())
        yield services, ctx, result


def test_result_and_process_feedback_are_independent_and_default_composes(sample):
    services, ctx, result = sample
    request = EvidenceInput(ctx=ctx, result=result)
    result_evidence = ResultFeedbackEvidence(services)(request)
    process_evidence = ProcessFeedbackEvidence(services)(request)
    default = DefaultEvidenceComposition(services)
    composed = default(request)

    assert result_evidence.result == process_evidence.result == result
    assert result_evidence.process == []
    assert result_evidence.result_feedback[0].values["metrics"] == {"mse": 0.4}
    assert result_evidence.result_feedback[0].evidence == [str(result.artifacts.workspace.parent / "result.json")]
    # The result carried by the process method is a measurement envelope, not selected feedback.
    assert process_evidence.result_feedback == []
    assert process_evidence.process[0].values["error_type"] == "TimeoutError"
    assert process_evidence.process[0].values["scope_id"] == "probe-001"
    assert [type(method) for method in default.methods] == [ResultFeedbackEvidence, ProcessFeedbackEvidence]
    assert composed.result_feedback == result_evidence.result_feedback
    assert composed.process == process_evidence.process


def test_facts_and_reflection_are_separate_distillers(sample):
    services, ctx, result = sample
    evidence = DefaultEvidenceComposition(services)(EvidenceInput(ctx=ctx, result=result))
    request = DistillInput(ctx=ctx, evidence=evidence)

    facts = FactsOnlyDistiller(services)(request)
    assert services.reasoner.calls == []
    assert facts.memories == []
    assert facts.insights[0].kind == "experiment_facts"
    assert facts.insights[0].content["metrics"] == result.metrics
    assert facts.insights[0].evidence == [str(result.artifacts.workspace.parent / "result.json")]
    assert result.protocol_id in facts.insights[0].conditions
    assert "interpretation" not in facts.insights[0].content

    reflection = ReflectiveSummaryDistiller(services)(request)
    assert reflection.insights == []
    assert len(reflection.memories) == 1
    from openrse.methods import method_prompt
    assert len(services.reasoner.calls) == 1
    task, payload, response_type = services.reasoner.calls[0]
    assert task == "distill_experience" and response_type is MemoryDraft
    assert all(payload[key] == value for key, value in evidence.model_dump(mode="json").items())
    assert payload["goal"] == ctx.scenario.goal
    assert payload["method_instructions"] == method_prompt("reflective_summary")["method_instructions"]
    assert payload["method_prompt"] == method_prompt("reflective_summary")["method_prompt"]


def test_reusable_method_distiller_is_explicitly_unimplemented_without_side_effects(sample):
    services, ctx, result = sample
    before = services.store.snapshot()
    distilled = ReusableMethodsDistiller(services)(DistillInput(ctx=ctx, evidence=EvidenceBundle(result=result)))
    assert distilled.insights[0].content["procedure"]
    assert services.store.snapshot() == before
    assert services.reasoner.calls[0][0] == "reusable_methods"


@pytest.mark.parametrize("method,method_id", [
    (SelectionStatisticsUpdater, "selection_statistics"),
    (ResearchToolsUpdater, "research_tools"),
    (ResearchModelUpdater, "research_model"),
])
def test_planned_updaters_reject_execution_instead_of_reporting_success(sample, method, method_id):
    services, ctx, result = sample
    evidence = EvidenceBundle(result=result)
    experience = FactsOnlyDistiller(services)(DistillInput(ctx=ctx, evidence=evidence))
    before = services.store.snapshot()
    with pytest.raises(ValueError, match="attributed plan"):
        method(services)(UpdateInput(ctx=ctx, result=result, evidence=evidence, experience=experience))
    assert services.store.snapshot() == before
    assert services.reasoner.calls == []


def test_default_manifest_declares_evidence_composition_and_individual_aliases(sample):
    services, ctx, result = sample
    registry = MethodRegistry()
    register_methods(registry)
    catalog = {(item["step"], item["method_id"]): item for item in registry.catalog()}
    evidence_manifest = catalog["select_evidence", "default"]
    assert evidence_manifest["kind"] == "composite"
    assert [item["method_id"] for item in evidence_manifest["components"]] == [
        "result_feedback", "process_feedback",
    ]
    assert len({item["implementation"] for item in evidence_manifest["components"]}) == 2
    assert catalog["distill_experience", "default"]["kind"] == "alias"
    assert catalog["distill_experience", "default"]["components"][0]["method_id"] == "reflective_summary"
    assert catalog["apply_update", "default"]["components"][0]["method_id"] == "context_memory"

    output = SelectEvidenceStep(services, registry).run(EvidenceInput(ctx=ctx, result=result))
    assert output.result_feedback and output.process
    assert services.store.get("step:001:select_evidence")["method"]["components"] == [
        {"id": "result_feedback", "version": "1"},
        {"id": "process_feedback", "version": "2"},
    ]


def test_explicit_fact_reflection_composition_preserves_both_and_rejects_incompatible_memory_update(sample):
    services, ctx, result = sample
    registry = MethodRegistry()
    register_methods(registry)
    services.config.methods.distill_experience = ["facts_only", "reflective_summary"]
    evidence = EvidenceBundle(result=result)
    experience = DistillExperienceStep(services, registry).run(DistillInput(ctx=ctx, evidence=evidence))
    assert len(experience.insights) == len(experience.memories) == 1
    assert experience.insights[0].content["metrics"] == {"mse": 0.4}
    assert len(services.reasoner.calls) == 1
    assert services.store.get("step:001:distill_experience")["method"]["components"] == [
        {"id": "facts_only", "version": "1"},
        {"id": "reflective_summary", "version": "2"},
    ]
    receipt = ApplyUpdateStep(services, registry).run(UpdateInput(
        ctx=ctx, result=result, evidence=evidence, experience=experience))
    assert len(receipt.memory_ids) == 2
    assert any("0.4" in m["fact"] for m in services.store.memories())


@pytest.mark.parametrize("step,method_id,implementation", [
    ("distill_experience", "reusable_methods", ReusableMethodsDistiller),
    ("apply_update", "selection_statistics", SelectionStatisticsUpdater),
    ("apply_update", "research_tools", ResearchToolsUpdater),
    ("apply_update", "research_model", ResearchModelUpdater),
])
def test_planned_instances_retain_typed_factory_and_fail_preflight(sample, step, method_id, implementation):
    services, _, _ = sample
    registry = MethodRegistry()
    register_methods(registry)
    manifest = next(item for item in registry.catalog()
                    if (item["step"], item["method_id"]) == (step, method_id))
    assert manifest["status"] == "implemented"
    assert manifest["implementation"] == f"{implementation.__module__}.{implementation.__qualname__}"
    before = services.store.snapshot()
    assert registry.resolve(step, method_id).factory is implementation
    assert services.store.snapshot() == before


@pytest.mark.parametrize("duplicate", ["target", "memory_id"])
def test_update_receipt_composition_rejects_conflicting_destinations(sample, duplicate):
    _, ctx, result = sample
    request = UpdateInput(
        ctx=ctx, result=result, evidence=EvidenceBundle(result=result), experience=DistilledExperience(),
    )
    first = UpdateReceipt(
        after_version=0, memory_ids=["memory-1"],
        updates=[CapabilityUpdate(target="policy", version="v1")],
    )
    second = UpdateReceipt(
        after_version=0,
        memory_ids=["memory-1" if duplicate == "memory_id" else "memory-2"],
        updates=[CapabilityUpdate(target="policy" if duplicate == "target" else "tools", version="v2")],
    )
    with pytest.raises(ValueError, match="duplicate"):
        combine_updates(request, [first, second])


def test_distinct_update_instances_compose_persist_and_resume(sample):
    services, ctx, result = sample
    registry = MethodRegistry()
    register_methods(registry)
    services.config.methods.apply_update = ["test_statistics", "test_rule"]
    calls = []

    class StatisticsUpdate:
        def __init__(self, shared):
            self.store = shared.store

        def __call__(self, request):
            calls.append("statistics")
            self.store.put_once("test-statistics", dict(request.evidence.result.metrics))
            return UpdateReceipt(after_version=request.ctx.memory_version, updates=[
                CapabilityUpdate(target="test_statistics", version="stats-v1"),
            ])

    class RuleUpdate:
        def __init__(self, shared):
            self.store = shared.store

        def __call__(self, request):
            calls.append("rule")
            self.store.put_once("test-rule", request.experience.memories[0].recommendation)
            return UpdateReceipt(after_version=request.ctx.memory_version, updates=[
                CapabilityUpdate(target="test_rule", version="rule-v1"),
            ])

    registry.register("apply_update", "test_statistics", StatisticsUpdate)
    registry.register("apply_update", "test_rule", RuleUpdate)
    flow = EvolutionModule(services, registry)
    first = flow.run(result, ctx)
    resumed = flow.run(result, ctx)

    assert first == resumed
    assert calls == ["statistics", "rule"]
    assert first.memory_ids == []
    assert first.after_version == 0
    assert [(update.target, update.version) for update in first.updates] == [
        ("test_statistics", "stats-v1"), ("test_rule", "rule-v1"),
    ]
    assert services.store.get("test-statistics") == {"mse": 0.4}
    assert services.store.get("test-rule") == "Repeat before generalizing."
    assert set(services.store.get("capabilities")) == {"test_statistics", "test_rule"}
    assert services.store.memories() == []
