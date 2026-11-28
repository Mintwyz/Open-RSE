"""Guard the real task's fixed checkpoint/protocol and bounded source edits."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openrse.contracts import ResearchInsight, ScenarioSpec
from openrse.tasks.tiger.adapter import TigerTaskAdapter
from openrse.tasks.tiger.protocol import REVISION, file_hash, input_fingerprint, load_manifest
from openrse.runtime.workspace import copy_workspace, source_digest


@pytest.fixture
def tiger(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "evaluate.py").write_text("# fixed\ndef recommend(x):\n    return x\n\ndef load_model(x):\n    return x\n")
    t5 = source / "upstream/genrec/modules/t5.py"
    t5.parent.mkdir(parents=True)
    t5.write_text("class T5:\n    def _beam_search(self, x):\n        return x\n")
    data = tmp_path / "input"
    data.mkdir()
    (data / "metadata.json").write_text("{}")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixed-weights")
    digest = file_hash(checkpoint)
    manifest = {"upstream_revision": REVISION, "epochs": 2, "seed": 2024, "beam": 30,
        "input": str(data), "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "data_sha256": input_fingerprint(data), "source_sha256": source_digest(source),
        "protocol_id": f"beauty-full-validation/beam30/top10/{digest}"}
    path = tmp_path / "task.json"
    path.write_text(json.dumps(manifest))
    scenario = ScenarioSpec(repository=source, adapter="tiger", task_manifest=path,
        metric="ndcg_at_10", direction="max", protocol_id=manifest["protocol_id"])
    adapter = TigerTaskAdapter()
    adapter.inspect(scenario)
    return adapter, scenario, manifest


def test_source_and_checkpoint_are_pinned(tiger):
    adapter, scenario, manifest = tiger
    Path(manifest["checkpoint"]).write_bytes(b"other-weights")
    with pytest.raises(ValueError, match="checkpoint changed"):
        adapter.inspect(scenario)


def test_validation_data_is_pinned(tiger):
    adapter, scenario, manifest = tiger
    (Path(manifest["input"]) / "metadata.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="data changed"):
        adapter.inspect(scenario)


def test_only_selected_function_bodies_can_change(tiger, tmp_path):
    adapter, scenario, _ = tiger
    candidate = tmp_path / "candidate"
    copy_workspace(scenario.repository, candidate)
    path = candidate / "evaluate.py"
    original = path.read_text()
    path.write_text(original.replace("return x", "return x + 1", 1))
    adapter.validate_changes(scenario.repository, candidate)
    path.write_text(path.read_text().replace("# fixed", "# modified"))
    with pytest.raises(ValueError, match="body"):
        adapter.validate_changes(scenario.repository, candidate)
    path.write_text(original.replace("def recommend(x)", "def recommend(x, y)"))
    with pytest.raises(ValueError, match="body"):
        adapter.validate_changes(scenario.repository, candidate)


def test_fixed_protocol_rejects_boolean_scores_and_modified_predictions(tiger, tmp_path):
    adapter, _, manifest = tiger
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "validation.npz").write_bytes(b"predictions")
    (output / "checkpoint.pt").write_bytes(Path(manifest["checkpoint"]).read_bytes())
    (output / "protocol.json").write_text(json.dumps(manifest))
    report = {key: manifest[key] for key in ("protocol_id", "checkpoint_sha256", "data_sha256")}
    report.update(purpose="formal", beam=30, predictions_sha256=file_hash(output / "validation.npz"),
                  metrics={"ndcg_at_10": True})
    path = output / "metrics.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="booleans"):
        adapter.read_evaluation(output)
    report["metrics"]["ndcg_at_10"] = 0.1
    path.write_text(json.dumps(report))
    assert adapter.read_evaluation(output)["ndcg_at_10"] == 0.1
    (output / "validation.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="predictions changed"):
        adapter.read_evaluation(output)


def test_manifest_rejects_different_training_protocol(tiger):
    _, scenario, manifest = tiger
    manifest["epochs"] = 1
    scenario.task_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pinned"):
        load_manifest(scenario.task_manifest)


@pytest.mark.parametrize(("status", "improved"), [("success", True), ("failed", None)])
def test_scripted_reusable_method_uses_recorded_decoding_action(tiger, status, improved):
    adapter, scenario, manifest = tiger
    action = {"reverse_collision_order": True}
    ledger = SimpleNamespace(store={"execution_plan:exp-001": {"proposal": {"action": action}}})
    reasoner, _ = adapter.scripted_services(ledger)
    evidence = {"result": {
        "experiment_id": "exp-001", "status": status, "protocol_id": manifest["protocol_id"],
        "artifacts": {"workspace": str(scenario.repository)},
        "analysis": {"feedback": [{"kind": "effect", "values": {"metric_delta": 0.1}}]},
    }}
    result = reasoner.complete("reusable_methods", {"evidence": evidence}, ResearchInsight)
    assert result.content["action"] == action
    assert result.content["improved"] is improved


def test_decoding_planner_receives_actual_source_evidence(tiger, tmp_path):
    from openrse.contracts import AppConfig, KnowledgeBundle, KnowledgeSource, PlanDetails, ProposalSpec, ResearchContext, ScopeSpec
    from openrse.methods import MethodServices
    from openrse.proposal.interfaces import PlanInput
    from openrse.proposal.methods import DecodingPlanBuilder
    adapter, scenario, _ = tiger
    facts = adapter.knowledge(scenario, None)
    assert "def recommend" in facts["source"]["evaluate.py"]["text"]
    knowledge = KnowledgeBundle(sources=[KnowledgeSource(source="task-source", excerpt=json.dumps(facts))])
    class Reasoner:
        def complete(self, task, payload, response_type):
            assert payload["planning_domain"] == "decoding"
            assert payload["knowledge"]["sources"][0]["excerpt"] == json.dumps(facts)
            return PlanDetails(implementation_task="A manually specified test plan")
    services = MethodServices(config=AppConfig(scenario=scenario), store=None, reasoner=Reasoner())
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=scenario)
    proposal = ProposalSpec(proposal_id="test", hypothesis="test", change_object="recommend", expected_impact="unknown", verification="full validation")
    result = DecodingPlanBuilder(services)(PlanInput(ctx, proposal, ScopeSpec(task_id=scenario.task_id), knowledge))
    assert result.implementation_task
