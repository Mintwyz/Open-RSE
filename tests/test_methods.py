"""Verify the public extension boundary, rather than only built-in behavior."""
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.config import load_config
from openrse.contracts import MethodsConfig, ProposalBatch, ProposalSpec, Selection
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore

PROJECT = Path(__file__).resolve().parents[1]


def configuration(tmp_path):
    config = load_config(PROJECT / "configs/demo.yaml")
    config.run_root = tmp_path
    config.budget.max_rounds = 1
    return config


def test_catalog_covers_each_step_and_planned_methods_never_fall_back(tmp_path):
    registry = build_registry()
    config = configuration(tmp_path)
    selected = registry.selected(config)
    assert {method["step"] for method in selected} == set(MethodsConfig.model_fields)
    assert len(selected) == 13
    assert all(method["status"] == "implemented" for method in selected)
    assert all(method["status"] == "implemented" for method in registry.catalog())
    config.methods.select_proposal = "probe_screening"
    with pytest.raises(ValueError, match="probe_screening"):
        ResearchOrchestrator(config, tmp_path / "unstarted", registry=registry).run()
    assert not (tmp_path / "unstarted").exists()
    config.methods.select_proposal = "typo"
    with pytest.raises(ValueError, match="Unknown method"):
        ResearchOrchestrator(config, tmp_path / "unstarted", registry=registry).run()


def test_replace_selector_without_changing_workflow_or_other_methods(tmp_path):
    config = configuration(tmp_path)
    config.methods.select_proposal = "choose_last"
    received = []

    def choose_last(request):
        received.append(request)
        return Selection(proposal_id=request.proposals.proposals[-1].proposal_id,
                         rationale="Custom deterministic selector")

    registry = build_registry().register("select_proposal", "choose_last", lambda services: choose_last,
                                         version="team-v1")
    run_dir = tmp_path / "custom"
    result = ResearchOrchestrator(config, run_dir, registry=registry).run()
    assert result["champion"] == "exp-001"
    assert len(received) == 1
    with RunStore(run_dir, create=False) as store:
        assert store.get("step:001:select_proposal")["output"]["proposal_id"] == "p3"
        assert store.get("step:001:select_proposal")["method"] == {"id": "choose_last", "version": "team-v1"}
        assert store.get("step:001:build_plan")["method"]["id"] == "default"
        steps = [event["details"]["step"] for event in store.events()
                 if event["kind"] == "step" and event["details"]["round_id"] == "001"
                 and event["details"]["status"] == "success"]
        assert steps == list(MethodsConfig.model_fields)
    assert ResearchOrchestrator(config, run_dir, registry=registry).run() == result
    assert len(received) == 1
    changed = build_registry().register("select_proposal", "choose_last", lambda services: choose_last,
                                        version="team-v2")
    with pytest.raises(ValueError, match="implementations changed"):
        ResearchOrchestrator(config, run_dir, registry=changed).run()


@pytest.mark.parametrize("invalid", ["count", "duplicates", "selection"])
def test_method_semantic_failure_is_not_checkpointed_as_success(tmp_path, invalid):
    config = configuration(tmp_path)
    registry = build_registry()
    if invalid == "selection":
        name = "select_proposal"
        implementation = lambda request: Selection(proposal_id="unknown", rationale="Invalid")
    else:
        name = "generate_proposals"

        def implementation(request):
            # Valid-shaped objects can still violate the cross-field step contract.
            batch = ProposalBatch(proposals=[ProposalSpec(
                proposal_id=f"p{index}", hypothesis="Adjust training",
                change_object="learning_rate", expected_impact="To be measured",
                verification="Use fixed validation protocol") for index in range(request.count)])
            if invalid == "count":
                return ProposalBatch(proposals=batch.proposals[:1])
            return ProposalBatch(proposals=[batch.proposals[0]] * request.count)

    setattr(config.methods, name, "invalid_test")
    registry.register(name, "invalid_test", lambda services: implementation)
    run_dir = tmp_path / invalid
    with pytest.raises(ValueError):
        ResearchOrchestrator(config, run_dir, registry=registry).run()
    with RunStore(run_dir, create=False) as store:
        assert store.get(f"step:001:{name}")["status"] == "failed"
        assert store.get("result:exp-001") is None
        assert store.get("champion")["experiment_id"] == "baseline"
