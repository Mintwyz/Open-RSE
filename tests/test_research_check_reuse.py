"""Reuse executable observers, never their measurements, across attempts and probes."""
import json
from types import SimpleNamespace

import pytest

from openrse.execution.checks import Observation
from openrse.execution.checks import CheckProgram, CheckSuite, NamedCheckProgram, verify_research
from openrse.runtime.budget import BudgetExceeded, BudgetLedger, call_context
from openrse.store import RunStore
from test_executable_research_checks import check_case


SCRIPT = '''import json,runpy,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
actual=runpy.run_path(str(Path(p['candidate_source'])/'model.py'))['predict'](3)
print(json.dumps(dict(passed=actual==6,summary='Measured response',observations={'response':actual})))
'''


def next_attempt(request, *, model="def predict(x): return 3*x\n", experiment=None):
    directory = request.ctx.run_dir / (experiment or "attempt-2")
    workspace = directory / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "model.py").write_text(model, encoding="utf-8")
    plan = request.plan.model_copy(deep=True)
    if experiment:
        plan.experiment_id = experiment
        plan.kind = "formal"
    return SimpleNamespace(ctx=request.ctx, plan=plan, workspace=workspace, directory=directory)


def program_reasoner(script=SCRIPT):
    calls = []
    def complete(task, payload, response_type):
        calls.append(task)
        return CheckProgram(python_source=script, rationale="Measure current source behavior")
    return SimpleNamespace(complete=complete), calls


@pytest.mark.parametrize("formal", [False, True])
def test_program_reused_but_current_source_reexecuted(check_case, formal):
    services, request = check_case
    services.reasoner, calls = program_reasoner()
    assert verify_research(services, request, "intent")[0].values["passed"] is True
    following = next_attempt(request, experiment="formal-001" if formal else None)
    result = verify_research(services, following, "intent")[0].values
    assert calls == ["resolve_intent_check"]
    assert result["passed"] is False
    assert result["records"][0]["observations"]["response"] == 9
    assert result["program_reused_from"]
    assert result["source"]["candidate"] != result["source"]["parent"]


def test_probe_to_formal_reuse_reads_new_checkpoint_not_old_pass(check_case):
    services, request = check_case
    for source, value in ((request.workspace, 6), (request.ctx.champion.artifacts.workspace, 3)):
        artifacts = source.parent / "artifacts"
        artifacts.mkdir()
        (artifacts / "checkpoint.pt").write_text(str(value), encoding="utf-8")
    script = '''import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
value=int(Path(p['candidate_artifact_files']['checkpoint.pt']).read_text())
print(json.dumps(dict(passed=value==6,summary='Measured checkpoint',observations={'weight':value})))
'''
    services.reasoner, calls = program_reasoner(script)
    assert verify_research(services, request, "mechanism")[0].values["passed"] is True
    following = next_attempt(request, experiment="formal-001", model="def predict(x): return 2*x\n")
    (following.directory / "artifacts").mkdir()
    (following.directory / "artifacts/checkpoint.pt").write_text("9", encoding="utf-8")
    result = verify_research(services, following, "mechanism")[0].values
    assert calls == ["resolve_mechanism_check"]
    assert result["passed"] is False and result["records"][0]["observations"]["weight"] == 9


@pytest.mark.parametrize("alteration", ["criterion", "program", "shared", "environment"])
def test_reuse_rejects_changed_binding_or_integrity(check_case, monkeypatch, alteration):
    import openrse.execution.checks as checks
    services, request = check_case
    services.reasoner, calls = program_reasoner()
    verify_research(services, request, "intent")
    following = next_attempt(request)
    if alteration == "criterion":
        following.plan.details.observations[0].criterion = "The response equals exactly six"
    elif alteration == "environment":
        original = checks._environment_identity
        monkeypatch.setattr(checks, "_environment_identity", lambda *args: original(*args) | {"version": "changed"})
    else:
        path = next(request.ctx.run_dir.glob("research_check_programs/*/programs.json"))
        saved = json.loads(path.read_text(encoding="utf-8"))
        if alteration == "program":
            saved["content"]["programs"]["response"]["python_source"] += "\n# changed\n"
        else:
            saved["content"]["shared_files"]["injected.py"] = "value=42\n"
        path.write_text(json.dumps(saved), encoding="utf-8")
    verify_research(services, following, "intent")
    assert calls == ["resolve_intent_check", "resolve_intent_check"]


@pytest.mark.parametrize("binding", ["absolute_path", "source_hash"])
def test_attempt_bound_program_is_not_cross_input_cached(check_case, binding):
    services, request = check_case
    value = str(request.workspace.resolve()) if binding == "absolute_path" else "a" * 64
    services.reasoner, calls = program_reasoner(SCRIPT + "\nUNUSED_BINDING=" + repr(value))
    verify_research(services, request, "intent")
    verify_research(services, next_attempt(request), "intent")
    assert len(calls) == 2
    assert not list(request.ctx.run_dir.glob("research_check_programs/*/programs.json"))


@pytest.mark.parametrize("payload,status", [
    ({"passed": False, "summary": "Prediction differs", "observations": {"response": 9}}, "failed"),
    ({"passed": False, "summary": "Exception", "observations": {"failures": ["RuntimeError: CPU unavailable"]}}, "error"),
    ({"passed": False, "summary": "Exception", "observations": {"candidate_probe_error": "RuntimeError: CPU unavailable"}}, "error"),
    ({"passed": False, "summary": "No checkpoint", "observations": {"evidence_status": "unavailable"}}, "unavailable"),
    ({"status": "error", "summary": "Exception", "observations": {"reason": "Cannot execute"}}, "error"),
    ({"passed": False, "summary": "Measured error", "observations": {"prediction_error": 0.2}}, "failed"),
])
def test_structured_status_preserves_legacy_boolean_outcomes(payload, status):
    measured = Observation.model_validate(payload)
    assert measured.status == status
    assert measured.passed is (False if status == "failed" else None)


def test_reported_execution_error_can_repair_but_negative_science_cannot(check_case):
    services, request = check_case
    calls = []
    def complete(task, payload, response_type):
        calls.append(task)
        if len(calls) == 1:
            return CheckProgram(python_source="import json; print(json.dumps(dict(passed=False,summary='CPU unavailable',"
                "observations={'failures':['RuntimeError: unknown feature flag']})))", rationale="Broken loader")
        return CheckProgram(python_source=SCRIPT, rationale="Correct the executable loader")
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")[0].values
    assert result["passed"] is True and result["checker_repairs"] == 1
    assert calls == ["resolve_intent_check", "repair_intent_check"]
    failed = verify_research(services, next_attempt(request), "intent")[0].values
    assert failed["status"] == "failed" and failed["passed"] is False
    assert len(calls) == 2


def test_unavailable_is_not_a_measured_failure_or_repair(check_case):
    services, request = check_case
    services.reasoner, calls = program_reasoner("import json; print(json.dumps(dict(passed=False,"
        "summary='Checkpoint unavailable', observations={'evidence_status':'unavailable'})))")
    result = verify_research(services, request, "intent")[0].values
    assert result["status"] == "unavailable" and result["passed"] is None
    assert len(calls) == 1


def test_generation_and_repairs_share_persistent_child_quota(check_case):
    services, request = check_case
    services.config.budget.observation_max_calls = 2
    with RunStore(request.ctx.run_dir / "ledger") as store:
        ledger = BudgetLedger(store, max_calls=30, max_calls_per_round=30)
        services.runner = SimpleNamespace(ledger=ledger)
        calls = []
        def complete(task, payload, response_type):
            ledger.record_call(0.0)
            calls.append(task)
            return CheckProgram(python_source="raise RuntimeError('loader error')", rationale="Broken checker")
        services.reasoner = SimpleNamespace(complete=complete)
        token = call_context.set({"round": "001"})
        try:
            result = verify_research(services, request, "intent")[0].values
            assert result["status"] == "error" and result["passed"] is None
            assert len(calls) == 2
            second = verify_research(services, next_attempt(request), "intent")[0].values
            assert second["status"] == "error" and len(calls) == 2
            assert ledger.snapshot()["calls"] == 2
        finally:
            call_context.reset(token)


def test_checker_quota_keeps_completed_measurement_and_error_for_remaining(check_case):
    services, request = check_case
    request.plan.details.observations.append(request.plan.details.observations[0].model_copy(update={"name": "broken"}))
    services.config.budget.observation_max_calls = 2
    with RunStore(request.ctx.run_dir / "ledger") as store:
        ledger = BudgetLedger(store, max_calls=30, max_calls_per_round=30)
        services.runner = SimpleNamespace(ledger=ledger)
        calls = []
        def complete(task, payload, response_type):
            ledger.record_call(0.0)
            calls.append(task)
            broken = dict(python_source="raise RuntimeError('broken loader')", rationale="Broken loader")
            if task.startswith("resolve"):
                return CheckSuite(programs=[NamedCheckProgram(name="response", python_source=SCRIPT, rationale="Measure"),
                                            NamedCheckProgram(name="broken", **broken)])
            return CheckProgram(**broken)
        services.reasoner = SimpleNamespace(complete=complete)
        token = call_context.set({"round": "001"})
        try:
            result = verify_research(services, request, "intent")
            assert [item.values["status"] for item in result] == ["passed", "error"]
            assert result[0].values["records"][0]["observations"]["response"] == 6
            assert "cumulative" in result[1].summary and len(calls) == 2
        finally:
            call_context.reset(token)


def test_global_budget_stop_is_not_swallowed_by_checker_quota(check_case):
    services, request = check_case
    services.reasoner = SimpleNamespace(complete=lambda *args: (_ for _ in ()).throw(
        BudgetExceeded("Cancelled", scope="cancelled")))
    with pytest.raises(BudgetExceeded) as stopped:
        verify_research(services, request, "intent")
    assert stopped.value.scope == "cancelled"
