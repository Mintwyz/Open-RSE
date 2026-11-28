"""Each execution technique owns an independently selectable typed method."""
from pathlib import Path

import pytest

from openrse.config import load_config
from openrse.contracts import (AgentTaskResult, ArtifactBundle, ExperimentPlan,
                               ExperimentResult, PlanDetails, ProposalSpec,
                               ResearchContext)
from openrse.execution.interfaces import AnalysisInput, ImplementationInput, TrainingInput
from openrse.execution.methods import (EffectAnalysisMethod, HypothesisAnalysisMethod,
                                       IntentVerificationMethod, MechanismVerificationMethod,
                                       SegmentDiagnosticsMethod, register_methods)
from openrse.execution.steps import AnalyzeResultStep
from openrse.methods import MethodRegistry, MethodServices
from openrse.store import RunStore


PROJECT = Path(__file__).resolve().parents[1]


class RecordingReasoner:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        return response_type.model_validate({
            "summary": "The observed change supports the proposed hypothesis.",
            "hypothesis_verdict": "supported",
            "feedback": [
                {"kind": "effect", "summary": "Model-generated effect must not substitute measured effect."},
                {"kind": "extra", "summary": "Additional model feedback."},
            ],
        })


@pytest.fixture
def analysis_case(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    reasoner = RecordingReasoner()
    with RunStore(tmp_path / "run") as store:
        shared = MethodServices(config=config, store=store, reasoner=reasoner)
        baseline = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline",
            status="success", protocol_id=config.scenario.protocol_id, checks_passed=True,
            metrics={"mse": 2.0}, artifacts=ArtifactBundle(workspace=config.scenario.repository))
        ctx = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario,
                              champion=baseline)
        plan = ExperimentPlan(experiment_id="exp-001", round_id="001",
            protocol_id=config.scenario.protocol_id,
            proposal=ProposalSpec(proposal_id="p1", hypothesis="A larger learning rate reduces validation MSE.",
                change_object="model.json", expected_impact="Lower MSE", verification="Fixed validation"),
            details=PlanDetails(implementation_task="Adjust the learning rate."))
        yield shared, AnalysisInput(ctx, plan, {"mse": 0.5}), reasoner


def test_effect_and_hypothesis_are_independent_methods(analysis_case):
    shared, request, reasoner = analysis_case
    effect = EffectAnalysisMethod(shared)(request)
    assert reasoner.calls == []
    assert [item.kind for item in effect.feedback] == ["effect"]
    values = effect.feedback[0].values
    assert values["metrics"] == {"mse": 0.5}
    assert values["parent_metrics"] == {"mse": 2.0}
    assert values["metric_delta"] == -1.5
    assert values["protocol_id"] == request.plan.protocol_id
    assert effect.hypothesis_verdict == "inconclusive"

    hypothesis = HypothesisAnalysisMethod(shared)(request)
    assert len(reasoner.calls) == 1
    assert reasoner.calls[0][1]["metric_delta"] == -1.5
    assert [item.kind for item in hypothesis.feedback] == ["hypothesis", "extra"]
    assert hypothesis.hypothesis_verdict == "supported"
    assert hypothesis.feedback[0].values["hypothesis"] == request.plan.proposal.hypothesis


def test_baseline_analysis_methods_do_not_call_model(analysis_case):
    shared, request, reasoner = analysis_case
    baseline = request.plan.model_copy(update={"kind": "baseline", "experiment_id": "baseline"})
    request = AnalysisInput(request.ctx, baseline, request.metrics)
    assert [item.kind for item in EffectAnalysisMethod(shared)(request).feedback] == ["effect"]
    assert HypothesisAnalysisMethod(shared)(request).feedback == []
    assert reasoner.calls == []


def test_instances_are_selectable_alone_and_default_explicitly_composes_them(analysis_case):
    shared, request, reasoner = analysis_case
    registry = register_methods(MethodRegistry())
    shared.config.methods.analyze_result = "effect_analysis"
    effect = AnalyzeResultStep(shared, registry).run(request, scope_id="effect-only")
    assert [item.kind for item in effect.feedback] == ["effect"]
    assert reasoner.calls == []

    shared.config.methods.analyze_result = "hypothesis_analysis"
    hypothesis = AnalyzeResultStep(shared, registry).run(request, scope_id="hypothesis-only")
    assert [item.kind for item in hypothesis.feedback] == ["hypothesis", "extra"]
    assert len(reasoner.calls) == 1

    shared.config.methods.analyze_result = ["effect_analysis", "hypothesis_analysis"]
    selection = AnalyzeResultStep(shared, registry)
    composed = selection.run(request, scope_id="explicit-composition")
    assert [item.kind for item in composed.feedback] == ["effect", "hypothesis", "extra"]
    assert composed.hypothesis_verdict == "supported"
    assert len(reasoner.calls) == 2

    shared.config.methods.analyze_result = "default"
    default = AnalyzeResultStep(shared, registry)
    assert [child["id"] for child in default.identity["components"]] == [
        "effect_analysis", "hypothesis_analysis"]
    assert default.run(request, scope_id="default-composition") == composed
    assert len(reasoner.calls) == 3
    saved = shared.store.get("step:default-composition:analyze_result")
    assert saved["method"] == default.identity


def test_catalog_retains_independent_atomic_and_planned_instances():
    registry = register_methods(MethodRegistry())
    catalog = {(item["step"], item["method_id"]): item for item in registry.catalog()}
    default = catalog["analyze_result", "default"]
    assert default["kind"] == "composite"
    assert [child["method_id"] for child in default["components"]] == [
        "effect_analysis", "hypothesis_analysis"]
    assert len({child["implementation"] for child in default["components"]}) == 2
    evaluation = catalog["evaluate", "default"]
    assert evaluation["kind"] == "alias"
    assert evaluation["components"][0]["method_id"] == "fixed_protocol"
    assert catalog["evaluate", "fixed_protocol"]["kind"] == "atomic"
    for step, identifier, method_class in (
        ("implement_and_check", "intent_verification", IntentVerificationMethod),
        ("run_training", "mechanism_verification", MechanismVerificationMethod),
        ("analyze_result", "segment_diagnostics", SegmentDiagnosticsMethod),
    ):
        item = catalog[step, identifier]
        assert item["status"] == "implemented"
        assert item["kind"] == "atomic"
        assert item["implementation"].endswith("." + method_class.__name__)
        assert registry.resolve(step, identifier).factory is method_class


@pytest.mark.parametrize("method_class", [IntentVerificationMethod, MechanismVerificationMethod,
                                         SegmentDiagnosticsMethod])
def test_planned_methods_have_their_own_typed_failures(analysis_case, method_class):
    shared, analysis, reasoner = analysis_case
    workspace = analysis.ctx.scenario.repository
    if method_class is IntentVerificationMethod:
        request = ImplementationInput(analysis.ctx, analysis.plan, workspace, shared.store.run_dir,
            AgentTaskResult(task_id="exp-001-analyze", status="success"))
    elif method_class is MechanismVerificationMethod:
        request = TrainingInput(analysis.ctx, analysis.plan, workspace,
                                shared.store.run_dir / "artifacts", shared.store.run_dir)
    else:
        request = analysis
    with pytest.raises(ValueError, match="Task lacks"):
        method_class(shared)(request)
    assert reasoner.calls == []
