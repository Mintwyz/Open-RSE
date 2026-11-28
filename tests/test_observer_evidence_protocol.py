"""Exercise the self-test and final observer against the same explicit evidence."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from openrse.execution import check_runner
from openrse.execution.checks import Observation
from openrse.execution.checks import CheckProgram, verify_research
from openrse.runtime.research_context import _evidence_views
from openrse.runtime.research_context import research_context
from openrse.runtime.workspace import file_digest, source_digest
from test_executable_research_checks import check_case


PARAMETER_CHECK = '''import hashlib,importlib.util,json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
spec=importlib.util.spec_from_file_location('support',p['check_helper'])
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
log=helper.command_log(p,'candidate','training')
assert not (Path(p['candidate_artifacts'])/'logs').exists()
lr=float(p['observed_execution']['candidate']['cli_parameters']['learning-rate'])
assert log.read_text().strip()=='optimizer_step lr='+str(lr)
print(json.dumps(dict(passed=lr==0.002,summary='Observed runtime parameter and log',
 observations={'learning_rate':lr,'log_sha256':hashlib.sha256(log.read_bytes()).hexdigest()})))
'''


def parameter_receipts(request):
    request.plan.details.observations[0].kind = "mechanism"
    request.plan.details.execution.parameters = {"learning_rate": 0.002}
    request.artifacts = request.directory / "artifacts"
    for source, rate in ((request.workspace, 0.002), (request.ctx.champion.artifacts.workspace, 0.001)):
        artifacts = source.parent / "artifacts"
        artifacts.mkdir(exist_ok=True)
        (artifacts / "training.json").write_text(json.dumps({
            "candidate_argv": [sys.executable, "train.py", "--learning-rate", str(rate)],
            "trained_source_sha256": source_digest(source), "settings": {"learning_rate": rate},
            "execution": {"optimizer_steps": 1}}), encoding="utf-8")
        logs = source.parent / "training"
        logs.mkdir()
        (logs / "command.log").write_text("optimizer_step lr=" + str(rate), encoding="utf-8")


def test_parameter_checker_selftest_and_final_share_explicit_log_and_observed_facts(check_case):
    services, request = check_case
    parameter_receipts(request)
    selftests = []
    def complete(task, payload, response_type):
        evidence = request.ctx.run_dir / "self-test"
        evidence.mkdir()
        facts = research_context(services, request.ctx, request.plan, candidate_artifacts=request.artifacts)
        visible, facts, mounts, _ = _evidence_views(request, payload, evidence, facts, (), native=True)
        path = evidence / "input.json"
        path.write_text(json.dumps(visible), encoding="utf-8")
        script = evidence / "check.py"
        script.write_text(PARAMETER_CHECK, encoding="utf-8")
        result = subprocess.run([sys.executable, "-I", "-B", check_runner.__file__, "--check", str(script),
                                 str(path), "--name", "response"],
                                cwd=evidence, capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert result.returncode == 0, result.stderr
        measured = json.loads(result.stdout)
        assert measured["passed"] is True
        selftests.append(measured)
        assert not (Path(facts["candidate_artifacts"]["directory"]) / "logs").exists()
        return CheckProgram(python_source=PARAMETER_CHECK, rationale="Read actual argv and bound log snapshots")
    services.reasoner = SimpleNamespace(complete=complete)
    receipt = verify_research(services, request, "mechanism")[0].values
    assert receipt["status"] == "passed"
    assert receipt["records"][0]["observations"] == selftests[0]["observations"]
    assert receipt["records"][1]["observations"]["learning_rate"] == 0.001
    assert receipt["records"][1]["passed"] is False
    control = json.loads((request.directory / "research_checks/mechanism/response/checker-0/parent_control.input.json").read_text())
    assert control["source_sha256"]["candidate"] == control["source_sha256"]["parent"] == receipt["source"]["parent"]


@pytest.mark.parametrize("parent_lr,candidate_lr,expected", [
    (0.1, 0.2, "passed"), (None, 0.2, "unavailable"), (0.2, 0.2, "failed"), (0.1, 0.01, "failed")])
def test_parent_control_compares_actual_values_to_unchanged_target(check_case, parent_lr, candidate_lr, expected):
    services, request = check_case
    request.plan.details.execution.parameters = {"sparse_lr": 0.2}
    observation = request.plan.details.observations[0]
    observation.kind = "mechanism"
    observation.criterion = "The first optimizer update uses sparse_lr=0.2, not merely a peak of 0.2"
    request.artifacts = request.directory / "artifacts"
    for source, value in ((request.workspace, candidate_lr), (request.ctx.champion.artifacts.workspace, parent_lr)):
        artifacts = source.parent / "artifacts"
        artifacts.mkdir(exist_ok=True)
        (artifacts / "training.json").write_text(json.dumps({"candidate_argv": [sys.executable, "train.py"],
            "optimizer_first_steps": [] if value is None else [{"optimizer_class": "torch.optim.adagrad.Adagrad",
                "param_groups": [{"group": 0, "lr": value}], "optimizer_step_call": 1}]}), encoding="utf-8")
    # The parent's launcher has no override. A measured default is still usable evidence.
    script = '''import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
target=p['frozen_target_execution']['parameters']['sparse_lr']
rows=p['observed_execution']['candidate']['optimizer_first_steps']
actual=next((row['param_groups'][0]['lr'] for row in rows if row['optimizer_class']=='torch.optim.adagrad.Adagrad'),None)
status='unavailable' if actual is None else 'passed' if actual==target else 'failed'
print(json.dumps(dict(passed=None if actual is None else actual==target,status=status,
 summary='Measured first update versus frozen target',observations={'target':target,'actual':actual,'role':p['control_role']})))
'''
    selftests, calls = {}, []
    def complete(task, payload, response_type):
        calls.append(task)
        root = request.ctx.run_dir / "control-selftest"
        root.mkdir(exist_ok=True)
        program, packet = root / "check.py", root / "input.json"
        program.write_text(script, encoding="utf-8")
        packet.write_text(json.dumps(payload), encoding="utf-8")
        for control in ("candidate", "parent_control"):
            run = subprocess.run([sys.executable, "-I", "-B", check_runner.__file__, "--check", str(program),
                                  str(packet), "--control", control], capture_output=True, text=True, timeout=30)
            assert run.returncode == 0, run.stderr
            selftests[control] = json.loads(run.stdout)
        return CheckProgram(python_source=script, rationale="Read actual first-step receipts, preserve candidate target")
    services.reasoner = SimpleNamespace(complete=complete)
    original = request.plan.model_dump(mode="json")
    receipt = verify_research(services, request, "mechanism")[0].values
    assert receipt["status"] == expected
    assert receipt["criterion"] == observation.criterion
    for record in receipt["records"]:
        assert record["observations"] == selftests[record["control"]]["observations"]
        assert record["observations"]["target"] == 0.2
    assert request.plan.model_dump(mode="json") == original
    assert verify_research(services, request, "mechanism")[0].values == receipt
    assert calls == ["resolve_mechanism_check"]


def test_control_packet_cannot_mutate_candidate_or_frozen_target():
    original = {"candidate_execution": {"parameters": {"lr": 0.2}},
                "parent_execution": {"parameters": {}},
                "observed_execution": {"candidate": {"lr": 0.2}, "parent": {"lr": 0.1}}}
    snapshot = json.loads(json.dumps(original))
    parent = check_runner.comparison_packet(original, "parent_control")
    parent["candidate_execution"]["parameters"]["lr"] = 99
    parent["observed_execution"]["candidate"]["lr"] = 99
    assert parent["frozen_target_execution"]["parameters"] == {"lr": 0.2}
    assert original == snapshot


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_model_metadata_fact_provenance_resolves_to_copied_bound_file(check_case, executor):
    services, request = check_case
    parameter_receipts(request)
    request.ctx.scenario.executor = executor
    names = ("inference_model.json", "model_params.json", "model_config.json", "training_config.json",
             "checkpoint_metadata.json")
    for name in names:
        path = request.artifacts / ("preprocessing/" + name if name == "inference_model.json" else name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"embedding_dim":128}', encoding="utf-8")
    (request.artifacts / "preprocessing/feature_map.json").write_text('{"private":"features"}', encoding="utf-8")
    facts = research_context(services, request.ctx, request.plan, candidate_artifacts=request.artifacts)
    evidence = request.ctx.run_dir / "metadata-evidence"
    evidence.mkdir()
    _, visible, mounts, _ = _evidence_views(request, {}, evidence, facts, ())
    provenance = visible["research_execution"]["observed_execution"]["candidate"]["provenance"]
    for name in names:
        key = "preprocessing/" + name if name == "inference_model.json" else name
        entry = provenance[key]
        path = Path(entry["path"])
        if executor == "docker":
            guest = "/evidence/candidate"
            assert entry["path"].startswith(guest + "/")
            path = Path(mounts[guest]) / entry["path"][len(guest) + 1:]
        assert path.is_file() and file_digest(path) == entry["sha256"]
    root = Path(mounts["/evidence/candidate"]) if executor == "docker" else Path(visible["candidate_artifacts"]["directory"])
    assert not (root / "preprocessing/feature_map.json").exists()


def test_fixable_repository_advisory_does_not_skip_observation(check_case):
    services, request = check_case
    services.store = SimpleNamespace(get=lambda key, default=None:
        {"response": "Synchronize model.json in implementation; no plan change required"}
        if key.startswith("research_observation_issues:") else default)
    seen = []
    original = services.reasoner
    def complete(task, payload, response_type):
        seen.append(payload["input"]["advisories"])
        return original.complete(task, payload, response_type)
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")[0].values
    assert result["status"] == "passed" and len(seen) == 1
    assert "Synchronize model.json" in seen[0][0]["message"]
    assert not list((request.directory / "research_checks").rglob("unresolved.json"))


@pytest.mark.parametrize("legacy", [False, True])
def test_failed_measurement_cannot_pass_using_static_fallback(legacy):
    evidence = {"dynamic_completed": False, "dynamic_status": {
        "candidate_rc": 1, "parent_rc": 1, "candidate_timeout": False, "parent_timeout": False}}
    payload = {"passed": True, "status": "passed", "summary": "Static wiring passed after execution failed",
               "observations": evidence if legacy else {"static_wiring": True},
               "executions": [] if legacy else [check_runner.execution_record(
                   subprocess.CompletedProcess([], 1, "", "FileNotFoundError"), name="required forward")]}
    result = Observation.model_validate(payload)
    assert result.status == "error" and result.passed is None


def test_static_fallback_error_is_repaired_boundedly_not_recorded_as_science_pass(check_case):
    services, request = check_case
    calls = []
    script = "import json; print(json.dumps(dict(passed=True,status='passed',summary='Static fallback',observations={" \
             "'dynamic_completed':False,'dynamic_status':{'candidate_rc':1,'parent_rc':1}})))"
    def complete(*args):
        calls.append(args[0])
        return CheckProgram(python_source=script, rationale="Incorrect static fallback")
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")[0].values
    assert result["status"] == "error" and result["passed"] is None and len(calls) == 3


def test_selftest_normalizes_the_same_legacy_static_fallback_error(tmp_path):
    script = tmp_path / "check.py"
    script.write_text("import json; print(json.dumps(dict(passed=True,status='passed',summary='Static fallback',"
        "observations={'dynamic_completed':False,'dynamic_status':{'candidate_rc':1,'parent_rc':1}})))", encoding="utf-8")
    packet = tmp_path / "input.json"
    packet.write_text('{"observation":{}}', encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-B", check_runner.__file__, "--check", str(script), str(packet)],
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0
    measured = json.loads(result.stdout)
    assert measured["status"] == "error" and measured["passed"] is None


def test_deliberate_negative_control_exception_is_not_an_execution_error():
    execution = check_runner.execution_record(ValueError("expected input rejection"),
        name="reject invalid input", negative_control=True, expected_exception="ValueError")
    result = Observation.model_validate({"passed": True, "status": "passed", "summary": "Invalid input rejected",
        "observations": {"failures": ["ValueError: expected input rejection"]}, "executions": [execution]})
    assert result.status == "passed" and result.passed is True


def test_intentional_negative_process_exit_is_not_an_execution_error():
    execution = check_runner.execution_record(subprocess.CompletedProcess([], 7, "", "expected rejection"),
        name="reject invalid CLI", negative_control=True, expected_returncode=7)
    result = Observation.model_validate({"passed": True, "summary": "Invalid CLI rejected",
        "observations": {"invalid_cli_rejected": True}, "executions": [execution]})
    assert result.status == "passed" and result.passed is True
