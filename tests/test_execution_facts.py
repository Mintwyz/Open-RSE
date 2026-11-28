"""Keep requested configuration, real invocation and optimizer observations distinct."""

import json
from types import SimpleNamespace

import pytest

from openrse.contracts import (AppConfig, ArtifactBundle, ExperimentResult, ExecutionSpec,
                               ProposalSpec, ResearchContext, ScenarioSpec, ScopeSpec)
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.methods import planning_execution_context
from openrse.runtime.research_context import research_context
from openrse.runtime.research_context import execution_evidence
from openrse.store import RunStore
from openrse.runtime.workspace import file_digest


@pytest.fixture
def measured_context(tmp_path):
    source = tmp_path / "parent/workspace"
    artifacts = source.parent / "artifacts"
    source.mkdir(parents=True)
    artifacts.mkdir()
    (source / "train.py").write_text("import argparse\np=argparse.ArgumentParser()\n"
        "p.add_argument('--learning-rate', default=.001)\n"
        "p.add_argument('--embedding-dim', default=64)\n"
        "p.add_argument('--num-layers', default=3)\n"
        "p.add_argument('--rank-k', default=8)\n")
    (source / "model.json").write_text('{"learning_rate":0.001}')
    metadata = artifacts / "preprocessing/inference_model.json"
    metadata.parent.mkdir()
    metadata.write_text(json.dumps({"learning_rate": .002, "embedding_dim": 128,
        "num_wukong_layers": 4, "fmp_rank_k": 24}))
    (artifacts / "execution.json").write_text(json.dumps({"execution": {"parameters": {}}}))
    (artifacts / "training.json").write_text(json.dumps({"kind": "baseline",
        "settings": {"learning_rate": .001}, "steps": 2,
        "candidate_argv": ["train.py", "--learning-rate", "0.002", "--embedding-dim", "128",
                           "--num-layers", "4", "--rank-k", "24"],
        "optimizer_first_steps": [{"optimizer_class": "torch.optim.Adam", "optimizer_step_call": 1,
                                   "param_groups": [{"group": 0, "lr": .002}]}]}))
    (artifacts / "checkpoint.pt").write_bytes(b"recorded model weights")
    files = {path.relative_to(artifacts).as_posix(): path for path in artifacts.rglob("*") if path.is_file()}
    parent = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
        protocol_id="test-protocol", metrics={"auc": .8}, checks_passed=True, code_version="parent",
        artifacts=ArtifactBundle(workspace=source, files=files, hashes={key: file_digest(path) for key, path in files.items()}))
    scenario = ScenarioSpec(repository=source, source_mode="source", protocol_id=parent.protocol_id)
    context = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=scenario, champion=parent)
    config = AppConfig(scenario=scenario)
    adapter = SimpleNamespace(execution_capabilities=lambda scenario: {
        "parameters": {"encoding": "scalar_cli", "default_entrypoint": "train.py"}})
    with RunStore(context.run_dir) as store:
        yield SimpleNamespace(config=config, adapter=adapter, store=store), context, metadata


def test_actual_parent_argv_and_model_config_override_neither_requested_nor_declared_defaults(measured_context):
    services, context, _ = measured_context
    plan = SimpleNamespace(details=SimpleNamespace(execution=ExecutionSpec(parameters={"learning_rate": .002})))
    facts = execution_evidence(services, context, plan)
    parent = facts["observed_execution"]["parent"]
    assert facts["requested_execution"]["parent"]["parameters"] == {}
    assert parent["recorded_settings"] == {"learning_rate": .001}
    assert parent["cli_parameters"]["learning-rate"] == .002
    assert parent["optimizer_first_steps"][0]["param_groups"][0]["lr"] == .002
    assert parent["cli_parameters"]["embedding-dim"] == 128
    assert parent["cli_parameters"]["num-layers"] == 4
    assert parent["cli_parameters"]["rank-k"] == 24
    assert parent["runtime_config"]["preprocessing/inference_model.json"]["embedding_dim"] == 128
    assert parent["runtime_config"]["preprocessing/inference_model.json"]["num_wukong_layers"] == 4
    assert parent["runtime_config"]["preprocessing/inference_model.json"]["fmp_rank_k"] == 24
    defaults = facts["declared_cli_defaults"]
    assert defaults["status"] == "declared_not_observed"
    assert (defaults["parameters"]["embedding-dim"], defaults["parameters"]["num-layers"],
            defaults["parameters"]["rank-k"]) == (64, 3, 8)
    assert not facts["changed"], "An override equal to the parent's actual launch value is a no-op"
    assert parent["provenance"]["training"]["binding"] == "frozen_artifact_hash"


def test_current_candidate_and_measured_probe_expose_actual_receipts_without_claiming_requested_values(measured_context):
    services, context, _ = measured_context
    current = context.run_dir / "current-artifacts"
    current.mkdir()
    (current / "training.json").write_text(json.dumps({"kind": "probe", "settings": {"learning_rate": .001},
        "candidate_argv": ["train.py", "--learning-rate", "0.003"], "steps": 1}))
    probe = context.champion.model_copy(update={"experiment_id": "probe-001-0", "kind": "probe"})
    services.store.put_once("result:probe-001-0", probe.model_dump(mode="json"))
    services.store.set("probe_selection:001", {"candidates": {"probe-001-0": {"status": "success"}}})
    plan = SimpleNamespace(experiment_id="new-candidate", kind="probe",
        details=SimpleNamespace(execution=ExecutionSpec(parameters={"learning_rate": .004})))
    facts = execution_evidence(services, context, plan, candidate_artifacts=current, selected_probe_id=probe.experiment_id)
    assert facts["candidate_execution"]["parameters"]["learning_rate"] == .004
    assert facts["observed_execution"]["candidate"]["cli_parameters"]["learning-rate"] == .003
    assert facts["observed_execution"]["candidate"]["optimizer_first_steps"] is None
    assert facts["observed_execution"]["candidate"]["status"] == "training_recorded"
    assert facts["observed_execution"]["probes"][probe.experiment_id]["status"] == "measured"
    assert facts["observed_execution"]["selected_probe_id"] == probe.experiment_id
    assert facts["observed_execution"]["candidate"]["provenance"]["training"]["sha256"] == file_digest(current / "training.json")


def test_parent_receipt_model_metadata_mutation_is_not_silently_relabelled_as_observed(measured_context):
    services, context, metadata = measured_context
    metadata.write_text('{"embedding_dim":64}')
    with pytest.raises(ValueError, match="evidence changed"):
        execution_evidence(services, context, None)


def test_planner_and_research_roles_receive_the_same_execution_facts(measured_context):
    services, context, _ = measured_context
    request = PlanInput(context, ProposalSpec(proposal_id="new", hypothesis="Try another setting",
                        change_object="learning rate", expected_impact="Unmeasured", verification="Inspect actual receipts"),
                        ScopeSpec(task_id=context.scenario.task_id))
    planned = planning_execution_context(services, request)["research_execution"]
    researched = research_context(services, context)["research_execution"]
    assert planned == researched
    assert researched["observed_execution"]["candidate"]["status"] == "not_observed"


def test_nested_protocol_optimizer_facts_remain_unknown_without_actual_step_records(measured_context):
    services, context, _ = measured_context
    current = context.run_dir / "protocol-artifacts"
    current.mkdir()
    (current / "protocol.json").write_text(json.dumps({"optimizer": {
        "steps": 3, "candidate_argv": ["train.py", "--learning-rate=0.003"]}}))
    facts = execution_evidence(services, context, None, candidate_artifacts=current)
    observed = facts["observed_execution"]["candidate"]
    assert observed["cli_parameters"]["learning-rate"] == .003
    assert observed["training"]["steps"] == 3
    assert observed["optimizer_first_steps"] is None
    assert observed["provenance"]["protocol"]["sha256"] == file_digest(current / "protocol.json")
