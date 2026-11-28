"""Task capabilities must reflect the implementation used by the running workflow."""
import json

import numpy as np
import pytest

from openrse.methods import build_registry
from openrse.contracts import (AppConfig, ArtifactBundle, ExperimentResult, KnowledgeBundle,
    ProposalBatch, ProposalSpec, ResearchContext, ScenarioSpec, ScopeSpec)
from openrse.execution.checks import _observation_mounts
from openrse.methods import MethodServices
from openrse.proposal.interfaces import GenerateInput
from openrse.proposal.steps import GenerateProposalsStep
from openrse.store import RunStore
from openrse.tasks import get_adapter


@pytest.mark.parametrize("task", ["hstu", "intsr", "onetrans", "rankmixer", "wukong"])
def test_legacy_learned_policy_still_ranks_the_adapters_own_actions(task, tmp_path):
    adapter = get_adapter(task)
    workspace = tmp_path / "source"
    workspace.mkdir()
    settings = adapter.action_settings
    (workspace / "model.json").write_text(json.dumps({k: v[0] for k, v in settings.items()}))
    scenario = ScenarioSpec(adapter=task, task_id=task, repository=workspace, source_mode="legacy",
                            metric=adapter.spec.METRIC, protocol_id=f"{task}-test")
    adapter.scenario = scenario
    champion = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
                                protocol_id=scenario.protocol_id, metrics={scenario.metric: 0.5},
                                artifacts=ArtifactBundle(workspace=workspace))
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=scenario, champion=champion)
    config = AppConfig(scenario=scenario, proposal_count=1)
    config.methods.generate_proposals = "learned_generation"
    registry = build_registry()
    with pytest.raises(ValueError, match="initial checkpoint"):
        registry.selected(config)
    preferred = adapter.actions(ctx)[-1]
    config.research_checkpoint = tmp_path / "policy.json"
    config.research_checkpoint.write_text(json.dumps({
        "protocol": scenario.protocol_id, "weights": {json.dumps(preferred, sort_keys=True): [2, 1]},
    }))
    registry.selected(config)
    with RunStore(ctx.run_dir) as store:
        services = MethodServices(config=config, store=store, adapter=adapter, reasoner=None)
        request = GenerateInput(ctx, ScopeSpec(task_id=task), KnowledgeBundle(), 1)
        output = GenerateProposalsStep(services, registry).run(request)
    assert [proposal.action for proposal in output.proposals] == [preferred]


@pytest.mark.parametrize("task", ["hstu", "intsr", "onetrans", "rankmixer", "wukong"])
def test_source_learned_generation_uses_model_guided_mutation_without_adapter_actions(task, tmp_path):
    from openrse.evolution.policy import descriptor, fit
    from openrse.workflow import write_json

    adapter = get_adapter(task)
    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "model.json").write_text(json.dumps({k: v[0] for k, v in adapter.action_settings.items()}))
    (workspace / "model.py").write_text("def score(x):\n    return x\n", encoding="utf-8")
    scenario = ScenarioSpec(adapter=task, task_id=task, repository=workspace, source_mode="source",
                            metric=adapter.spec.METRIC, protocol_id=f"{task}-test")
    adapter.scenario = scenario
    champion = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
        protocol_id=scenario.protocol_id, metrics={scenario.metric: 0.5}, checks_passed=True,
        artifacts=ArtifactBundle(workspace=workspace), code_version="parent")
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=scenario, champion=champion)
    config = AppConfig(scenario=scenario, proposal_count=1,
                       harnesses={"generate_proposals.learned_generation": "direct_llm"})
    config.methods.generate_proposals = "learned_generation"

    def proposal(name):
        return ProposalSpec(proposal_id=name, hypothesis=f"Test the {name} source mechanism", change_object=name,
                            verification="Observe changed forward behavior", expected_impact="Unmeasured")

    seeds = [proposal("attention"), proposal("regularization")]
    rows = [{"run": "independent", "protocol": scenario.protocol_id, "action": {"direction": seed.change_object},
             "proposal": descriptor(seed), "parent_score": 0.5, "gain": 1.0 if index == 0 else -1.0}
            for index, seed in enumerate(seeds)]
    config.research_checkpoint = tmp_path / "policy.json"
    write_json(config.research_checkpoint, fit(rows, scenario.protocol_id))

    class Reasoner:
        def __init__(self):
            self.parents = []

        def complete(self, task, payload, response_type):
            if payload.get("search_method") == "learned_mutation":
                self.parents = payload["learned_parents"]
                return ProposalBatch(proposals=[proposal("attention-with-residual-control")])
            return ProposalBatch(proposals=seeds)

    def forbidden(*args):
        raise AssertionError("Source generation must not read the task's preset action table")

    adapter.actions = forbidden
    reasoner = Reasoner()
    registry = build_registry()
    registry.selected(config)
    with RunStore(ctx.run_dir) as store:
        services = MethodServices(config=config, store=store, adapter=adapter, reasoner=reasoner)
        output = GenerateProposalsStep(services, registry).run(
            GenerateInput(ctx, ScopeSpec(task_id=task), KnowledgeBundle(), 1))
        assert any(event["kind"] == "policy_generation" for event in store.events())
    assert reasoner.parents[0]["proposal"]["change_object"] == "attention"
    assert output.proposals[0].change_object == "attention-with-residual-control"
    assert output.proposals[0].action == {}


def test_intsr_observer_mounts_hide_positive_position_and_labels(tmp_path):
    output = tmp_path / "observer"
    output.mkdir()
    for guest in ("/artifacts", "/parent-artifacts"):
        directory = tmp_path / guest.lstrip("/")
        directory.mkdir()
        prediction = directory / "validation.npz"
        np.savez(prediction, candidates=[[7, 1, 5]], scores=[[0.7, 0.1, 0.5]], ids=[101], groups=[0])
        np.savez(directory / "truth.npz", positives=[7])
        mounts = _observation_mounts(directory, guest, get_adapter("intsr"), output)
        assert [(m.guest, m.writable) for m in mounts] == [(guest + "/validation.npz", False)]
        assert mounts[0].host == output / (guest.lstrip("/") + "-blind.npz")
        with np.load(mounts[0].host, allow_pickle=False) as blind:
            assert set(blind.files) == {"ids", "groups", "candidates", "scores"}
            np.testing.assert_array_equal(blind["candidates"], [[1, 5, 7]])
            np.testing.assert_allclose(blind["scores"], [[0.1, 0.5, 0.7]])
        with np.load(prediction, allow_pickle=False) as canonical:
            np.testing.assert_array_equal(canonical["candidates"], [[7, 1, 5]])
        assert _observation_mounts(directory, guest, get_adapter("hstu"), output)[0].host == prediction


@pytest.mark.parametrize("source_mode", ["legacy", "source"])
def test_catalog_and_preflight_agree_on_fixed_decoding(source_mode, tmp_path):
    registry = build_registry()
    config = AppConfig(scenario=ScenarioSpec(adapter="hstu", repository=tmp_path, source_mode=source_mode))
    config.methods.build_plan = "decoding_plan"
    catalog = registry.catalog(config.scenario)
    decoding = next(m for m in catalog if (m["step"], m["method_id"]) == ("build_plan", "decoding_plan"))
    assert decoding["task_supported"] is False
    assert "hstu" not in decoding["adapters_by_protocol"][f"{source_mode}/task_default"]
    with pytest.raises(ValueError, match="decoding_plan is unsupported"):
        registry.selected(config)
    config.scenario.adapter = "tiger"
    registry.selected(config)
    config.methods.build_plan = "default"
    with pytest.raises(ValueError, match="training_plan is unsupported"):
        registry.selected(config)
