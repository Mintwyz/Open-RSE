"""Negative feasibility is request-bound; scientific limitations remain advisory."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openrse.contracts import (AgentTaskResult, AppConfig, ExecutionSpec, ExperimentPlan,
    PlanDetails, ProposalSpec, ScenarioSpec)
from openrse.execution.interfaces import Feasibility
from openrse.execution.methods import checked_references, feasibility, requested_feasibility
from openrse.execution.interfaces import RepositoryInput
from openrse.execution.methods import AnalyzeRepositoryMethod
from openrse.runtime.context import source_snapshot
from openrse.runtime.research_context import experiment_context
from openrse.tasks.autorse.execution import resolve_execution_spec
from openrse.runtime.workspace import file_digest
from test_submission_loop import native_loop, write_result_code


@pytest.fixture
def case(tmp_path):
    workspace, output = tmp_path / "workspace", tmp_path / "output"
    workspace.mkdir()
    output.mkdir()
    (workspace / "train.py").write_text(
        "import argparse\np = argparse.ArgumentParser()\n"
        "p.add_argument('--learning-rate', type=float, default=0.001)\np.parse_args()\n",
        encoding="utf-8")
    scenario = ScenarioSpec(repository=workspace, adapter="wukong", source_mode="source",
        editable_paths=["model.py"], python=sys.executable)
    services = SimpleNamespace(adapter=SimpleNamespace(
        resolve_execution_spec=resolve_execution_spec, required_artifacts=lambda: ["checkpoint.pt"]))
    ctx = SimpleNamespace(scenario=scenario)
    packet = experiment_context(services, ctx, "probe",
        ExecutionSpec(entrypoint="train.py", parameters={"dropout": 0.05}))
    response = requested_feasibility(packet, workspace, output)
    return SimpleNamespace(workspace=workspace, output=output, packet=packet, response=response)


def ready():
    return {"decision": "ready", "summary": "The bounded experiment can execute",
        "evidence": ["train.py"], "blockers": [], "required_plan_changes": []}


def blocked(constraint_id, evidence, *, requested_value=None, blocker="The selected execution cannot run"):
    return {"decision": "infeasible", "summary": blocker, "evidence": ["train.py"],
        "blockers": [blocker], "required_plan_changes": [], "blocking_evidence": [{
            "blocker_index": 0, "constraint_id": constraint_id,
            "summary": "A concrete check establishes this execution constraint violation",
            "evidence": evidence, "requested_value": requested_value}]}


def test_twenty_step_probe_and_parent_history_are_different_contracts(case, tmp_path):
    parent = tmp_path / "parent-training.json"
    parent.write_text(json.dumps({"optimizer_steps": 670, "auc": 0.963}), encoding="utf-8")
    assert case.packet["effective_execution"]["max_optimizer_steps"] == 20
    assert case.packet["hard_constraints"]["execution.max_optimizer_steps"]["rule"] == "upper_bound"
    assert case.packet["comparison"]["reference"] == "same_budget_candidates"
    assert case.packet["comparison"]["requires_metric_gain"] is False
    report = ready() | {"observation_issues": {
        "formal_auc": "20-step screening cannot establish a gain over the 670-step historical parent"}}
    assert case.response.model_validate(report).decision == "ready"
    unbound = blocked("execution.max_optimizer_steps", ["train.py"], requested_value=670,
        blocker="The 20-step probe cannot match the parent's 670-step AUC")
    with pytest.raises(ValidationError) as failure:
        case.response.model_validate(unbound)
    assert failure.value.errors(include_input=False)[0]["type"] == "wrong_execution_constraint_value"
    assert unbound["decision"] == "infeasible", "Validation must request clarification, never rewrite the decision"


@pytest.mark.parametrize("identifier", ["research.metric_gain", "parent.optimizer_steps", "execution.minimum_steps"])
def test_research_goal_and_historical_schedule_cannot_invent_hard_constraints(case, identifier):
    with pytest.raises(ValidationError) as failure:
        case.response.model_validate(blocked(identifier, ["train.py"], requested_value=670))
    assert failure.value.errors(include_input=False)[0]["type"] == "literal_error"


@pytest.mark.parametrize("evidence", [["missing-check.json"], ["../outside.json"], ["train.py", "missing-check.json"]])
def test_each_proof_file_must_exist_inside_declared_roots(case, evidence, tmp_path):
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValidationError) as failure:
        case.response.model_validate(blocked("execution.parameters", evidence,
            requested_value=case.packet["hard_constraints"]["execution.parameters"]["value"]))
    assert failure.value.errors(include_input=False)[0]["type"] == "missing_blocker_evidence"


def test_every_blocker_needs_its_own_index_and_valid_proof(case):
    report = blocked("execution.parameters", ["train.py"], requested_value={"dropout": 0.05})
    report["blockers"].append("A second independently claimed obstacle")
    with pytest.raises(ValidationError) as failure:
        case.response.model_validate(report)
    assert failure.value.errors(include_input=False)[0]["type"] == "unbound_execution_blocker"
    report["blocking_evidence"].append({**report["blocking_evidence"][0], "blocker_index": 1})
    assert len(case.response.model_validate(report).blocking_evidence) == 2
    report["blocking_evidence"][1]["blocker_index"] = 2
    with pytest.raises(ValidationError):
        case.response.model_validate(report)


def test_real_missing_entrypoint_has_a_request_bound_check_artifact(case):
    missing = "missing_train.py"
    assert not (case.workspace / missing).exists()
    packet = {**case.packet, "hard_constraints": {**case.packet["hard_constraints"],
        "execution.entrypoint": {**case.packet["hard_constraints"]["execution.entrypoint"], "value": missing}}}
    proof = case.output / "missing-entry.json"
    proof.write_text(json.dumps({"entrypoint": missing, "exists": (case.workspace / missing).exists(),
        "editable_paths": ["model.py"]}), encoding="utf-8")
    response = requested_feasibility(packet, case.workspace, case.output)
    report = response.model_validate(blocked("execution.entrypoint", [proof.name], requested_value=missing,
        blocker="The frozen entrypoint is absent and task permissions prohibit creating it"))
    result = AgentTaskResult(task_id="probe-analyze", status="success", data={"result": report.model_dump(mode="json")})
    references = checked_references(result, Feasibility.model_validate(report.model_dump()), case.workspace, case.output)
    assert references[str(proof.resolve())] == file_digest(proof)
    assert report.decision == "infeasible"


def test_real_unsupported_cli_in_uneditable_entrypoint_can_be_rejected(case):
    result = subprocess.run([sys.executable, "-I", "-B", str(case.workspace / "train.py"), "--dropout", "0.05"],
        cwd=case.workspace, text=True, capture_output=True)
    assert result.returncode == 2 and "unrecognized arguments" in result.stderr
    log = case.output / "cli-check.log"
    log.write_text(result.stderr, encoding="utf-8")
    report = case.response.model_validate(blocked("execution.parameters", [log.name],
        requested_value={"dropout": 0.05},
        blocker="Frozen CLI option is unsupported; the selected entrypoint cannot be changed under task permissions"))
    assert report.decision == "infeasible"
    assert report.blocking_evidence[0].summary != report.blockers[0], "Natural-language paraphrases do not need exact equality"


def test_existing_protected_source_can_support_a_permissions_blocker(case):
    protected = case.workspace / "evaluate.py"
    protected.write_text("score_protocol = 'fixed'\n", encoding="utf-8")
    proof = case.output / "permission-check.json"
    proof.write_text(json.dumps({"requested_change": protected.name,
        "permissions": case.packet["hard_constraints"]["task.permissions"]["value"],
        "allowed": False}), encoding="utf-8")
    before = source_snapshot(case.workspace)
    report = case.response.model_validate(blocked("task.permissions", [protected.name, proof.name],
        blocker="The plan requires a protected scorer change outside its editable paths"))
    assert report.decision == "infeasible" and source_snapshot(case.workspace) == before


def test_archived_negative_reports_remain_readable_but_new_requests_require_grounding(case):
    archived = {"decision": "infeasible", "summary": "Historical finding", "evidence": ["train.py"]}
    assert Feasibility.model_validate(archived).decision == "infeasible"
    with pytest.raises(ValidationError):
        case.response.model_validate(archived | {"blockers": ["A condition"], "required_plan_changes": []})
    assert case.response.model_validate(ready()).blocking_evidence == []


@pytest.mark.parametrize("data,accepted", [
    ({"details": {"blocking_finding": "The short probe cannot prove the formal AUC"}}, False),
    ({"result": {"decision": "infeasible", "summary": "Unsupported comparison claim",
        "evidence": ["train.py"], "blockers": ["The parent trained for 670 updates"],
        "required_plan_changes": []}}, False),
    ({"result": ready(), "details": {"blocking_finding": "A legacy comparison annotation"}}, True),
])
def test_custom_runner_cannot_bypass_new_request_binding_with_historical_report(case, monkeypatch, data, accepted):
    import openrse.execution.methods as methods

    requests = []

    def run(request):
        requests.append(request)
        return AgentTaskResult(task_id=request.task_id, status="success", data=data)

    services = SimpleNamespace(adapter=SimpleNamespace(resolve_execution_spec=resolve_execution_spec,
        required_artifacts=lambda: ["checkpoint.pt"]), runner=SimpleNamespace(run=run))
    scenario = ScenarioSpec(repository=case.workspace, adapter="wukong", source_mode="source",
        editable_paths=["model.py"], python=sys.executable)
    services.config = AppConfig(scenario=scenario)
    ctx = SimpleNamespace(scenario=scenario, memories=[])
    plan = ExperimentPlan(experiment_id="probe-001-0", round_id="001", kind="probe",
        protocol_id=scenario.protocol_id,
        proposal=ProposalSpec(proposal_id="dropout", hypothesis="Regularize interactions",
            change_object="model.py", expected_impact="AUC gain after formal confirmation", verification="Compare scores"),
        details=PlanDetails(implementation_task="Change dropout",
            execution=ExecutionSpec(entrypoint="train.py", parameters={"dropout": 0.05})))
    monkeypatch.setattr(methods, "agent_limits", lambda *args, **kwargs: {})
    monkeypatch.setattr(methods, "execution_context", lambda services, request, content: content)
    request = RepositoryInput(ctx, plan, case.workspace, case.output)
    if accepted:
        result = AnalyzeRepositoryMethod(services)(request)
        assert feasibility(result, required=True).decision == "ready"
    else:
        with pytest.raises(ValidationError):
            AnalyzeRepositoryMethod(services)(request)
    assert len(requests) == 1, "The post-gate must not start an additional agent loop"
    assert requests[0].context["experiment_purpose"]["effective_execution"]["max_optimizer_steps"] == 20
    assert requests[0].response_type is not None
    assert "blocking_evidence" in requests[0].context["required_feasibility_schema_in_data_result"]["properties"]


@pytest.mark.parametrize("source_name", ["train.py:2", "/workspace/train.py:2-3"])
def test_bound_source_proof_supports_source_locations_and_guest_aliases(case, source_name):
    report = case.response.model_validate(blocked("execution.parameters", [source_name],
        requested_value={"dropout": 0.05}))
    result = AgentTaskResult(task_id="analyze", status="success", data={"result": report.model_dump(mode="json")})
    refs = checked_references(result, report, case.workspace, case.output)
    assert refs[str((case.workspace / "train.py").resolve())] == file_digest(case.workspace / "train.py")


def test_bound_check_proof_is_hashed_and_rechecked_at_handoff(case):
    proof = case.output / "cli-check.json"
    proof.write_text('{"supported": false}', encoding="utf-8")
    report = case.response.model_validate(blocked("execution.parameters", ["/submission/cli-check.json"],
        requested_value={"dropout": 0.05}))
    result = AgentTaskResult(task_id="analyze", status="success", data={"result": report.model_dump(mode="json")})
    refs = checked_references(result, report, case.workspace, case.output)
    assert refs[str(proof.resolve())] == file_digest(proof)
    proof.unlink()
    with pytest.raises(ValueError, match="Bound blocking evidence is missing"):
        checked_references(result, report, case.workspace, case.output)


@pytest.mark.parametrize("location", ["result", "details.feasibility"])
def test_explicit_typed_report_takes_precedence_over_legacy_blocking_annotation(case, location):
    report = case.response.model_validate(blocked("execution.parameters", ["train.py"],
        requested_value={"dropout": 0.05}, blocker="The frozen CLI is unsupported under the source permissions"))
    data = {"details": {"blocking_finding": "Unrelated old finding that has no bound proof"}}
    if location == "result":
        data["result"] = report.model_dump(mode="json")
    else:
        data["details"]["feasibility"] = report.model_dump(mode="json")
    outcome = AgentTaskResult(task_id="analyze", status="success", data=data)
    parsed = feasibility(outcome, required=True)
    assert parsed.summary == report.summary
    assert parsed.model_dump(mode="json")["blocking_evidence"] == report.model_dump(mode="json")["blocking_evidence"]
    data["result"] = ready()
    assert feasibility(AgentTaskResult(task_id="ready", status="success", data=data), required=True).decision == "ready"


def test_invalid_explicit_typed_report_cannot_fall_back_to_historical_finding():
    result = AgentTaskResult(task_id="analyze", status="success", data={"result": {},
        "details": {"blocking_finding": "A historical annotation"}})
    with pytest.raises(ValidationError):
        feasibility(result, required=True)


def test_native_submit_corrects_parent_scale_blocker_in_existing_loop(native_loop):
    loop, request = native_loop, native_loop.request
    packet = {"kind": "probe", "effective_execution": {"max_optimizer_steps": 20},
        "formal_execution": {}, "comparison": {"reference": "same_budget_candidates", "requires_metric_gain": False},
        "hard_constraints": {"execution.max_optimizer_steps": {"kind": "execution_control", "field": "max_optimizer_steps",
            "value": 20, "rule": "upper_bound"}}}
    request.response_type = requested_feasibility(packet, request.workspace, request.output_dir)
    frozen = {"kind": "probe", "execution": {"max_optimizer_steps": 20}, "formal_hypothesis": "Improve the historical 670-step parent's AUC"}
    request.context = {"experiment_purpose": packet, "plan": frozen}
    report = blocked("execution.max_optimizer_steps", ["model.json"], requested_value=670,
        blocker="The probe must reach the parent's historical 670 updates to establish its AUC gain")
    report["evidence"] = ["model.json"]
    corrected = ready() | {"evidence": ["model.json"], "blocking_evidence": [],
        "observation_issues": {"formal_gain": "The probe screens equal-budget candidates; formal confirmation is later"}}
    bad = loop.helper("wrong-scale", write_result_code(request, {"files": ["model.json"], "result": report}))
    fix = loop.helper("phase-advisory", write_result_code(request, {"files": ["model.json"], "result": corrected}))
    before = source_snapshot(request.workspace)
    result, model = loop.run([[f"{bad} && openrse_submit"], [f"{fix} && openrse_submit"]], step_limit=2)
    assert result.status == "success", result.error
    assert result.data["result"]["decision"] == "ready"
    assert [a["status"] for a in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    assert result.diagnostics["attempts"][0]["issue"]["schema_error_type"] == "wrong_execution_constraint_value"
    assert len(model.histories) == len(loop.ledger.charges) == 2
    assert request.context["plan"] == frozen and source_snapshot(request.workspace) == before


def test_native_ready_with_comparison_advisory_needs_no_extra_model_turn(native_loop):
    loop, request = native_loop, native_loop.request
    request.response_type = requested_feasibility({"hard_constraints": {}}, request.workspace, request.output_dir)
    report = ready() | {"evidence": ["model.json"], "observation_issues": {"formal_gain": "Not established by short screening"}}
    script = loop.helper("ready", write_result_code(request, {"files": ["model.json"], "result": report,
        "details": {"blocking_finding": "A stale parent-scale comparison must not override ready"}}))
    result, model = loop.run([[f"{script} && openrse_submit"]], step_limit=1)
    assert result.status == "success" and len(model.histories) == len(loop.ledger.charges) == 1
    assert feasibility(result, required=True).decision == "ready"
