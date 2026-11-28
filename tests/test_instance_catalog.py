"""Guard instance independence and the identity of explicit compositions."""
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.contracts import AppConfig, KnowledgeBundle, ResearchContext, ScenarioSpec, ScopeSpec
from openrse.methods import MethodRegistry, MethodServices
from openrse.orchestrator import ResearchOrchestrator
from openrse.proposal.interfaces import KnowledgeInput
from openrse.proposal.steps import RetrieveKnowledgeStep
from openrse.store import RunStore
from openrse.workflow import InterruptedStepError


EXAMPLES = {
    "resolve_scope": {"open", "constrained"},
    "retrieve_knowledge": {"paper_retrieval", "task_diagnostics", "historical_experience"},
    "generate_proposals": {"evidence_reasoning", "explicit_search", "learned_generation"},
    "select_proposal": {"model_estimate", "probe_screening"},
    "build_plan": {"feature_plan", "model_plan", "training_plan"},
    "implement_and_check": {"intent_verification"},
    "run_training": {"mechanism_verification"},
    "evaluate": {"fixed_protocol"},
    "analyze_result": {"effect_analysis", "segment_diagnostics", "hypothesis_analysis"},
    "select_evidence": {"result_feedback", "process_feedback"},
    "distill_experience": {"facts_only", "reflective_summary", "reusable_methods"},
    "apply_update": {"context_memory", "selection_statistics", "research_tools", "research_model"},
}


def test_every_workflow_example_is_an_independent_atomic_class():
    catalog = {(item["step"], item["method_id"]): item for item in build_registry().catalog()}
    implementations = []
    for name, instances in EXAMPLES.items():
        for instance in instances:
            entry = catalog[name, instance]
            assert entry["kind"] == "atomic"
            assert entry["components"] == []
            assert entry["implementation"] is not None
            implementations.append(entry["implementation"])
    assert len(implementations) == 28
    assert len(set(implementations)) == 28


def test_planned_child_of_yaml_composition_is_rejected_before_run_creation(tmp_path):
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    registry = build_registry()
    registry.register("distill_experience", "pending_fixture", status="planned")
    config.methods.distill_experience = ["reflective_summary", "pending_fixture"]
    run_dir = tmp_path / "unstarted"
    with pytest.raises(NotImplementedError, match="pending_fixture"):
        ResearchOrchestrator(config, run_dir, registry=registry).run()
    assert not run_dir.exists()


def test_nested_aliases_cannot_hide_cycles_or_repeat_an_instance():
    registry = MethodRegistry()
    registry.set_combiner("retrieve_knowledge", lambda request, outputs: outputs[0])
    registry.register("retrieve_knowledge", "source", lambda services: lambda request: KnowledgeBundle())
    registry.register_alias("retrieve_knowledge", "alias", "source")
    with pytest.raises(ValueError, match="repeats an atomic instance"):
        registry.resolve("retrieve_knowledge", ["source", "alias"])
    registry.register_alias("retrieve_knowledge", "cycle_a", "cycle_b")
    registry.register_alias("retrieve_knowledge", "cycle_b", "cycle_a")
    with pytest.raises(ValueError, match="cycle"):
        registry.resolve("retrieve_knowledge", "cycle_a")


@pytest.mark.parametrize("changed", ["component", "combiner"])
def test_component_and_combiner_versions_guard_step_cache(tmp_path, changed):
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    config.methods.retrieve_knowledge = ["source"]
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=config.scenario)
    request = KnowledgeInput(ctx, ScopeSpec(task_id=config.scenario.task_id))
    calls = []

    def registry(component_version="1", combiner_version="1"):
        result = MethodRegistry()
        def factory(services):
            def retrieve(request):
                calls.append(request)
                return KnowledgeBundle()
            return retrieve
        result.register("retrieve_knowledge", "source", factory, version=component_version)
        result.set_combiner("retrieve_knowledge", lambda request, outputs: outputs[0], version=combiner_version)
        return result

    with RunStore(ctx.run_dir) as store:
        services = MethodServices(config=config, store=store, reasoner=None)
        RetrieveKnowledgeStep(services, registry()).run(request)
        assert len(calls) == 1
        updated = registry(component_version="2") if changed == "component" else registry(combiner_version="2")
        with pytest.raises(InterruptedStepError, match="method changed"):
            RetrieveKnowledgeStep(services, updated).run(request)
        assert len(calls) == 1
