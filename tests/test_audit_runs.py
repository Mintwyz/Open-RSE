import importlib.util
from pathlib import Path
import json

import pytest

from openrse.runtime.workspace import file_digest

PATH = Path(__file__).resolve().parents[1] / "scripts/audit_runs.py"
spec = importlib.util.spec_from_file_location("audit_runs", PATH)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


def test_canonical_audit_requires_the_full_phase_schedule_and_original_budget(tmp_path, monkeypatch):
    from openrse.tasks import acceptance

    config = matrix.load_config(matrix.task_config_path("wukong"))
    plan = matrix.task_plan("wukong", config)
    actual = config.model_copy(deep=True)
    actual.scenario.executor = "docker"
    actual.scenario.python = str(tmp_path / "task-python")
    request_path = tmp_path / "acceptance.request.json"
    request = {"config": actual.model_dump(mode="json"), "plan": plan}
    matrix.write_json(request_path, request)
    matrix.validate_canonical_request(tmp_path, config, plan)
    # The Workbench serializes all default method fields in its launch request.
    reloaded = matrix.archived_config(request["config"])
    snapshot_plan = matrix.task_plan("wukong", reloaded)
    assert snapshot_plan != plan
    matrix.write_json(request_path, request | {"plan": snapshot_plan})
    matrix.validate_canonical_request(tmp_path, config, plan)
    matrix.write_json(request_path, request | {"plan": plan | {"phases": plan["phases"][1:]}})
    with pytest.raises(ValueError, match="canonical task configuration or phases"):
        matrix.validate_canonical_request(tmp_path, config, plan)
    changed_phase = plan["phases"][0] | {"harnesses": {}}
    matrix.write_json(request_path, request | {"plan": plan | {"phases": [changed_phase, *plan["phases"][1:]]}})
    with pytest.raises(ValueError, match="canonical task configuration or phases"):
        matrix.validate_canonical_request(tmp_path, config, plan)
    actual.budget.max_calls += 1
    matrix.write_json(request_path, request | {"config": actual.model_dump(mode="json")})
    with pytest.raises(ValueError, match="canonical task configuration or phases"):
        matrix.validate_canonical_request(tmp_path, config, plan)

    calls = []

    def missing(directory, *, persist):
        calls.append((directory, persist))
        raise FileNotFoundError("named run missing")

    monkeypatch.setattr(acceptance, "refresh_report", missing)
    report = matrix.audit(tmp_path, None, None)
    assert not report["accepted"] and len(report["instances"]) == 28
    assert set(report["profiles"]) == set(matrix.PROFILES)
    assert calls == [(tmp_path / task, False) for task in matrix.PROFILES]
    assert all(evidence["missing"] == ["named run missing"] for evidence in report["profiles"].values())


def test_missing_independent_negative_control_never_passes(tmp_path):
    proof = tmp_path / "control.json"
    proof.write_text('{"wrong_goal_rejected":true}')
    ids = {"BX": "run1"}
    check = {
        "code": "v1",
        "runs": ids,
        "reviewer": "researcher",
        "finding": "goal mismatch",
        "passed": True,
        "evidence": [{"path": str(proof), "sha256": file_digest(proof)}],
    }
    assert matrix.external_attestation({"control": check}, "v1", "control", ids)
    assert not matrix.external_attestation({"control": check}, "v2", "control", ids)
    proof.write_text("different")
    assert not matrix.external_attestation({"control": check}, "v1", "control", ids)


def test_blind_parent_ranking_observer():
    import numpy as np
    from examples.observers.compare_predictions import compare

    ids = np.arange(100)
    original = {"ids": ids, "scores": np.arange(100, dtype=float)}
    assert not compare(original, {"ids": ids, "scores": 2 * original["scores"]})[1]
    assert compare(original, {"ids": ids, "scores": -original["scores"]})[1]
    rank = {"ids": ids, "top": np.tile(np.arange(10), (100, 1))}
    assert not compare(rank, rank)[1] and compare(rank, {**rank, "top": rank["top"][:, ::-1]})[1]
    group = {
        "ids": ids,
        "scores": np.tile(np.arange(100), (100, 1)),
        "groups": ids % 2,
        "candidates": np.tile(np.arange(100), (100, 1)),
    }
    only_one = group["scores"].copy()
    only_one[ids % 2 == 0] *= -1
    assert not compare(group, {**group, "scores": only_one})[1]
    assert compare(group, {**group, "scores": -group["scores"]})[1]


def test_compatibility_baseline_detects_one_replaced_method_at_constant_count():
    from openrse.methods import build_registry
    catalog=build_registry().catalog()
    assert matrix.registry_evidence(catalog)["matches"]
    catalog[0]={**catalog[0],"method_id":"replacement"}
    result=matrix.registry_evidence(catalog)
    assert result["count"]==42 and not result["matches"]


def test_named_consumer_must_be_a_typed_handoff_into_original_journal():
    subject="tiger/open/downstream_consumption"
    producer="method:001:resolve_scope:open"
    consumer="method:001:retrieve_knowledge:task_diagnostics"
    value={"task_id":"tiger","constraints":["fixed"]}
    packet={"scope":value,"other_note":value}
    sha=matrix.digest(packet)
    state={"main":{producer:{"step":"resolve_scope","round":"001","output":value},
        consumer:{"step":"retrieve_knowledge","round":"001","input_sha256":sha},"method_input:"+sha:packet}}
    assigned={"step_receipts":[{"phase":"main","component":producer}]}
    assert not matrix.named_consumption({subject:{"finding":"consumed"}},subject,assigned,state)
    handoff={"producer":{"phase":"main","key":producer},"consumer":{"phase":"main","key":consumer,"field":"scope"}}
    review={subject:{"handoff":handoff}}
    assert matrix.named_consumption(review,subject,assigned,state)
    handoff["consumer"]["field"]="other_note"
    assert not matrix.named_consumption(review,subject,assigned,state)
