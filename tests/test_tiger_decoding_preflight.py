"""Fixed-checkpoint preflight uses the staged decoder and independently archived rankings."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.contracts import ParentRankingControl, PlanDetails, ScenarioSpec
from openrse.execution.methods import FixedProtocolEvaluationMethod
from openrse.tasks.tiger import source_protocol
from openrse.tasks.tiger.adapter import TigerTaskAdapter
from openrse.tasks.tiger.preflight import check_decoding
from openrse.tasks.tiger.protocol import file_hash, input_fingerprint, write_json


def test_evaluation_command_binds_declared_control_to_the_measured_parent(tmp_path, monkeypatch):
    adapter = TigerTaskAdapter()
    adapter.source_mode, adapter.mode = True, "fixed_checkpoint"
    control = ParentRankingControl(parameters={"weight": 0}, user_count=200)
    details = PlanDetails(implementation_task="Evaluate a calibrated reranker", parent_ranking_control=control)
    plan = SimpleNamespace(kind="formal", details=details, parent_id="exp-001", protocol_id="shared")
    archive = tmp_path / "archived.npz"
    parent = SimpleNamespace(experiment_id=plan.parent_id, protocol_id="shared", checks_passed=True, status="success",
                             artifacts=SimpleNamespace(files={"validation": archive}, hashes={"validation": "expected"}))
    scenario = ScenarioSpec(adapter="tiger", source_mode="source", training_mode="fixed_checkpoint",
                            protocol_id="shared", python="python", repository=tmp_path,
                            task_manifest="task.json", command_timeout=30)
    request = SimpleNamespace(ctx=SimpleNamespace(champion=parent, scenario=scenario), plan=plan,
                              workspace=tmp_path, artifacts=tmp_path, directory=tmp_path)
    training = adapter.training_command(scenario, plan, tmp_path, tmp_path)
    requirement = json.loads(training.argv[training.argv.index("--parent-control-requirement") + 1])
    assert requirement == {"experiment_id": parent.experiment_id, **control.model_dump(exclude_none=True)}
    def run(command, directory):
        assert directory == tmp_path / "validation"
        actual = json.loads(command.argv[command.argv.index("--parent-control") + 1])
        assert actual == {**requirement, "sha256": "expected", "predictions": str(archive.resolve())}
        return SimpleNamespace(returncode=0, timed_out=False)
    monkeypatch.setattr(adapter, "read_evaluation", lambda directory: {"ndcg_at_10": 0.25})
    method = FixedProtocolEvaluationMethod(SimpleNamespace(adapter=adapter, jobs=SimpleNamespace(run=run)))
    assert method(request) == {"ndcg_at_10": 0.25}
    parent.protocol_id = "other"
    with pytest.raises(ValueError, match="same fixed protocol"):
        method(request)


@pytest.mark.parametrize("case", ["pass", "neutral_order_changed", "extra_beams", "changed_parent"])
def test_decode_preflight_checks_factual_and_neutral_settings(tmp_path, monkeypatch, case):
    view = tmp_path / "input"
    (view / "validation").mkdir(parents=True)
    users = np.arange(500, 720, dtype=np.int32)
    np.save(view / "validation/user_ids.npy", users)
    write_json(view / "metadata.json", {"validation_queries": len(users)})
    blind_hash = input_fingerprint(view)
    output = tmp_path / "artifacts"
    output.mkdir()
    weights = output / "checkpoint.pt"
    weights.write_bytes(b"fixed")
    write_json(output / "calibration.json", {"weight": 0.8, "window": 9})
    parent = tmp_path / "rankings.npz"
    top = np.tile(np.arange(11, 21), (len(users), 1))
    np.savez(parent, user_ids=users, top_items=top)
    control = {"user_count": 200, "experiment_id": "exp-001", "parameters": {"weight": 0},
               "predictions": str(parent), "sha256": file_hash(parent)}
    receipt = {"protocol_id": "frozen", "candidate_source_sha256": "source", "checkpoint_sha256": file_hash(weights),
               "calibration": {"sha256": file_hash(output / "calibration.json")}}
    seen = []

    def predict(stage, source, sample, scratch, recipe):
        selected = np.load(sample / "validation/user_ids.npy")
        assert stage == "evaluate" and recipe["data_sha256"] == input_fingerprint(sample)
        assert not (sample / "validation/target_items.npy").exists()
        assert np.array_equal(selected, users[:len(selected)])
        settings = json.loads((scratch.parent / "calibration.json").read_text())
        seen.append((len(selected), settings))
        emitted = top[:len(selected)].copy()
        if settings["weight"] or case == "neutral_order_changed":
            emitted[0] = emitted[0, ::-1]
        np.savez(scratch / "validation.npz", user_ids=selected, top_items=emitted)
        write_json(scratch / "inference.json", {"generated_beams": (len(selected) + int(case == "extra_beams")) * 30})

    monkeypatch.setattr(source_protocol, "launch_child", predict)
    if case == "changed_parent":
        control["sha256"] = "0" * 64
    if case == "pass":
        check_decoding(tmp_path, view, weights, {}, receipt, output, control)
    else:
        error = ValueError if case == "changed_parent" else source_protocol.InvalidCandidate
        with pytest.raises(error, match={"neutral_order_changed": "1/200", "extra_beams": "960 beams",
                                        "changed_parent": "parent predictions changed"}[case]):
            check_decoding(tmp_path, view, weights, {}, receipt, output, control)
    assert input_fingerprint(view) == blind_hash
    if case == "changed_parent":
        assert not seen
        return
    assert seen[0] == (32, {"weight": 0.8, "window": 9})
    evidence = json.loads((output / "decoding_preflight.json").read_text())
    assert evidence["checks"][-1]["passed"] == (case == "pass")
    if case != "extra_beams":
        assert seen[1] == (200, {"weight": 0, "window": 9})
        assert evidence["checks"][1]["mismatched_users"] == int(case == "neutral_order_changed")


@pytest.mark.parametrize("count", [20, 50])
@pytest.mark.parametrize("changed", [0, 4, 5])
def test_preflight_measures_frozen_ranking_change_threshold(tmp_path, monkeypatch, count, changed):
    from openrse.tasks.tiger.preflight import control_requirement, verify_receipt
    view = tmp_path / "input"
    (view / "validation").mkdir(parents=True)
    users = np.arange(100)
    np.save(view / "validation/user_ids.npy", users)
    write_json(view / "metadata.json", {"validation_queries": len(users)})
    before = input_fingerprint(view)
    output = tmp_path / "artifacts"
    output.mkdir()
    weights = output / "checkpoint.pt"
    weights.write_bytes(b"fixed")
    write_json(output / "calibration.json", {"mode": "rerank"})
    top = np.tile(np.arange(11, 21), (len(users), 1))
    parent = tmp_path / "parent.npz"
    np.savez(parent, user_ids=users, top_items=top)
    control = {"experiment_id": "baseline", "user_count": count, "min_changed_users": 5,
        "parameters": {"mode": "parent"}, "predictions": str(parent), "sha256": file_hash(parent)}
    receipt = {"protocol_id": "frozen", "candidate_source_sha256": "candidate", "checkpoint_sha256": file_hash(weights),
        "calibration": {"sha256": file_hash(output / "calibration.json")}}
    calls = []
    def predict(stage, source, sample, scratch, recipe):
        ids = np.load(sample / "validation/user_ids.npy")
        settings = json.loads((scratch.parent / "calibration.json").read_text())
        calls.append((len(ids), settings["mode"]))
        emitted = top[:len(ids)].copy()
        if settings["mode"] == "rerank":
            emitted[:changed] = emitted[:changed, ::-1]
        np.savez(scratch / "validation.npz", user_ids=ids, top_items=emitted)
        write_json(scratch / "inference.json", {"generated_beams": len(ids) * 30})
    monkeypatch.setattr(source_protocol, "launch_child", predict)
    if changed < 5:
        with pytest.raises(source_protocol.InvalidCandidate, match=f"changed {changed}/{count}"):
            check_decoding(tmp_path, view, weights, {}, receipt, output, control)
        assert calls == [(max(32, count), "rerank")]
    else:
        check_decoding(tmp_path, view, weights, {}, receipt, output, control)
        assert calls == [(max(32, count), "rerank"), (count, "parent")]
        verify_receipt(output, receipt, control_requirement(control), control["sha256"], users)
        record = json.loads((output / "decoding_preflight.json").read_text())
        record["checks"][0]["changed_users"] = 4
        write_json(output / "decoding_preflight.json", record)
        with pytest.raises(ValueError, match="required measured ranking change"):
            verify_receipt(output, receipt, control_requirement(control), control["sha256"], users)
    assert input_fingerprint(view) == before
