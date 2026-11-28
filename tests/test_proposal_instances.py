"""Independent proposal instances, their boundaries, and explicit composition."""
from pathlib import Path

import pytest

from openrse.config import load_config
from openrse.contracts import (
    ArtifactBundle, ExperimentResult, KnowledgeBundle, KnowledgeSource, MemoryRecord,
    PlanDetails, ProposalBatch, ProposalSpec, ResearchContext, ScopeSpec, Selection,
)
from openrse.methods import MethodRegistry, MethodServices
from openrse.proposal.flow import ProposalModule
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, PlanInput, ScopeInput, SelectInput
from openrse.proposal.methods import (
    ConstrainedScopeResolver, ExplicitSearchGenerator, FeaturePlanBuilder, HistoricalExperience,
    LearnedGenerationGenerator, ModelPlanBuilder, OpenScopeResolver, PaperRetrieval,
    ProbeScreeningSelector, TaskDiagnostics, combine_knowledge, register_methods,
)
from openrse.proposal.steps import RetrieveKnowledgeStep
from openrse.store import RunStore

PROJECT = Path(__file__).resolve().parents[1]


class RecordingReasoner:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        if task == "generate_proposals":
            output = {"proposals": [proposal(f"p{index}").model_dump()
                                     for index in range(payload["count"])]}
        elif task == "select_proposal":
            output = {"proposal_id": payload["proposals"][0]["proposal_id"], "rationale": "Evidence estimate"}
        elif task == "build_plan":
            output = {"implementation_task": "Adjust training learning rate", "changes": {"learning_rate": 0.1},
                      "checks": ["Measure validation MSE"]}
        else:
            raise AssertionError(task)
        return response_type.model_validate(output)


def proposal(identifier="p1"):
    return ProposalSpec(proposal_id=identifier, hypothesis="Test a training configuration",
                        change_object="model.json:learning_rate", expected_impact="Unmeasured improvement",
                        verification="Use fixed validation protocol")


@pytest.fixture
def setup(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    paper = tmp_path / "paper.md"
    paper.write_text("A user-supplied paper excerpt.", encoding="utf-8")
    config.scenario.knowledge_paths = [paper]
    config.scenario.constraints = ["Preserve evaluation data"]
    record = MemoryRecord(memory_id="m1", source_experiment="old-exp", task_id=config.scenario.task_id,
                          fact="Measured one experiment", interpretation="Task dependent",
                          recommendation="Recheck the effect", conditions="This task only", evidence=["old-result"])
    ctx = ResearchContext(
        run_dir=tmp_path / "run", round_id="001", scenario=config.scenario,
        memories=[record, record.model_copy(update={"memory_id": "retracted", "status": "retracted"}),
                  record.model_copy(update={"memory_id": "other-task", "task_id": "unrelated"})],
        champion=ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
                                  protocol_id=config.scenario.protocol_id, checks_passed=True, metrics={"mse": 1.0},
                                  artifacts=ArtifactBundle(workspace=config.scenario.repository), code_version="measured"),
    )
    reasoner = RecordingReasoner()
    with RunStore(ctx.run_dir) as store:
        services = MethodServices(config=config, store=store, reasoner=reasoner)
        registry = MethodRegistry()
        register_methods(registry)
        yield services, registry, ctx, reasoner


def test_slash_alternatives_are_distinct_atomic_classes(setup):
    _, registry, _, _ = setup
    catalog = {(item["step"], item["method_id"]): item for item in registry.catalog()}
    groups = {
        "resolve_scope": ["open", "constrained"],
        "retrieve_knowledge": ["paper_retrieval", "task_diagnostics", "historical_experience"],
        "generate_proposals": ["evidence_reasoning", "explicit_search", "learned_generation"],
        "select_proposal": ["model_estimate", "probe_screening"],
        "build_plan": ["feature_plan", "model_plan", "training_plan"],
    }
    for step, instances in groups.items():
        entries = [catalog[step, instance] for instance in instances]
        assert all(item["kind"] == "atomic" and item["implementation"] for item in entries)
        assert len({item["implementation"] for item in entries}) == len(instances)
    default = catalog["retrieve_knowledge", "default"]
    assert default["kind"] == "composite"
    assert [item["method_id"] for item in default["components"]] == groups["retrieve_knowledge"]
    assert catalog["build_plan", "default"]["components"][0]["method_id"] == "training_plan"
    assert catalog["build_plan", "feature_plan"]["status"] == "implemented"
    assert catalog["build_plan", "model_plan"]["status"] == "implemented"
    assert catalog["build_plan", "training_plan"]["status"] == "implemented"


@pytest.mark.parametrize("step,identifier,method,request_kind", [
    ("generate_proposals", "explicit_search", ExplicitSearchGenerator, "generate"),
    ("generate_proposals", "learned_generation", LearnedGenerationGenerator, "generate"),
    ("select_proposal", "probe_screening", ProbeScreeningSelector, "select"),
    ("build_plan", "feature_plan", FeaturePlanBuilder, "plan"),
    ("build_plan", "model_plan", ModelPlanBuilder, "plan"),
])
def test_planned_instances_have_typed_callable_locations_and_never_fall_back(
    setup, step, identifier, method, request_kind,
):
    services, registry, ctx, reasoner = setup
    scope = ScopeSpec(task_id=ctx.scenario.task_id, constraints=ctx.scenario.constraints)
    requests = {
        "generate": GenerateInput(ctx, scope, KnowledgeBundle(), 1),
        "select": SelectInput(ctx, ProposalBatch(proposals=[proposal()]), KnowledgeBundle()),
        "plan": PlanInput(ctx, proposal(), scope),
    }
    assert registry.resolve(step, identifier).factory is method
    setattr(services.config.methods, step, identifier)
    with pytest.raises(ValueError, match="unsupported"):
        from openrse.methods import build_registry
        build_registry().selected(services.config)
    assert reasoner.calls == []


def test_scope_instances_preserve_constraints_and_constrained_requires_them(setup):
    services, _, ctx, _ = setup
    opened = OpenScopeResolver(services)(ScopeInput(ctx))
    constrained = ConstrainedScopeResolver(services)(ScopeInput(ctx))
    assert opened.exploration_mode == "open"
    assert constrained.exploration_mode == "constrained"
    assert opened.constraints == constrained.constraints == ctx.scenario.constraints
    empty_ctx = ctx.model_copy(update={"scenario": ctx.scenario.model_copy(update={"constraints": []})})
    assert OpenScopeResolver(services)(ScopeInput(empty_ctx)).constraints == []
    with pytest.raises(ValueError, match="requires task constraints"):
        ConstrainedScopeResolver(services)(ScopeInput(empty_ctx))


def test_knowledge_instances_are_independently_selectable_and_composition_is_explicit(setup):
    services, registry, ctx, _ = setup
    request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
    documents = PaperRetrieval(services)(request)
    diagnosis = TaskDiagnostics(services)(request)
    history = HistoricalExperience(services)(request)
    assert len(documents.sources) == 1 and not documents.memories and not documents.diagnostics
    assert len(diagnosis.sources) == 1 and not diagnosis.memories
    assert diagnosis.diagnostics[0].values["metrics"] == {"mse": 1.0}
    assert [item.memory_id for item in history.memories] == ["m1"] and not history.diagnostics
    assert all(source.sha256 and source.conditions for bundle in (documents, diagnosis, history)
               for source in bundle.sources)

    services.config.methods.retrieve_knowledge = ["historical_experience", "paper_retrieval"]
    selected = RetrieveKnowledgeStep(services, registry).run(request)
    assert selected.sources == history.sources + documents.sources
    assert selected.memories == history.memories and not selected.diagnostics
    saved = services.store.get("step:001:retrieve_knowledge")
    assert [item["id"] for item in saved["method"]["components"]] == [
        "historical_experience", "paper_retrieval",
    ]

    spec = registry.resolve("retrieve_knowledge", "default")
    default_method = registry.bind(spec, services, KnowledgeBundle.model_validate)
    assert default_method(request) == combine_knowledge(request, [documents, diagnosis, history])


def test_paper_retrieval_reports_local_text_boundary(setup, tmp_path):
    services, _, ctx, _ = setup
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"not a parsed document")
    ctx.scenario.knowledge_paths = [path]
    with pytest.raises(ValueError, match=r"local \.md/\.txt only"):
        PaperRetrieval(services)(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))


def test_knowledge_composition_deduplicates_identical_evidence_and_rejects_conflicts(setup):
    _, _, ctx, _ = setup
    request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
    source = KnowledgeSource(source="paper:1", sha256="one", excerpt="Original evidence", conditions="Task A")
    bundle = KnowledgeBundle(sources=[source])
    assert combine_knowledge(request, [bundle, bundle]).sources == [source]
    conflict = KnowledgeBundle(sources=[source.model_copy(update={"sha256": "two", "excerpt": "Changed"})])
    with pytest.raises(ValueError, match="Conflicting knowledge source"):
        combine_knowledge(request, [bundle, conflict])


def test_default_proposal_flow_uses_training_instance_and_preserves_effective_scope(setup):
    services, registry, ctx, reasoner = setup
    services.config.methods.resolve_scope = "extra_constraint"

    def extra_constraint(request):
        return ScopeSpec(task_id=request.ctx.scenario.task_id,
                         constraints=[*request.ctx.scenario.constraints, "Preserve seed"], exploration_mode="constrained")

    registry.register("resolve_scope", "extra_constraint", lambda services: extra_constraint)
    plan = ProposalModule(services, registry).run(ctx)
    task, payload = reasoner.calls[-1]
    assert task == "build_plan" and payload["planning_domain"] == "training"
    assert payload["constraints"] == plan.constraints == ["Preserve evaluation data", "Preserve seed"]
    assert plan.details.changes == {"learning_rate": 0.1}
    saved = services.store.get("step:001:build_plan")
    assert saved["method"]["components"] == [{"id": "training_plan", "version": "1"}]
    assert (ctx.run_dir / "rounds" / "001" / "plan.json").is_file()
