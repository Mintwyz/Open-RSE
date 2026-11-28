"""Acceptance for the bounded execution fixes; real subprocesses and journals."""
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time
import os

import pytest

from openrse.contracts import AppConfig, ObservationSpec, AgentTaskResult
from openrse.execution.checks import (ResearchCheckFailure, CheckProgram, CheckSuite, NamedCheckProgram,
    CheckInterrupted, _program, verify_research)
from openrse.execution.interfaces import FrameworkFailure
from openrse.runtime.budget import BudgetLedger, BudgetExceeded, agent_limits, call_context, completion_groups
from openrse.runtime.submission import DelegatedTaskError
from openrse.store import RunStore
from openrse.workflow import InterruptedStepError
from test_executable_research_checks import check_case
from test_source_execution_control import setup_case, SourceWorker


SCRIPT = '''import json,runpy,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
actual=runpy.run_path(str(Path(p['candidate_source'])/'model.py'))['predict'](3)
print(json.dumps(dict(passed=actual==6,summary='Measured response',observations={'response':actual})))
'''


def two_checks(request):
    request.plan.details.observations.append(request.plan.details.observations[0].model_copy(update={"name": "second"}))


def test_batch_generation_receipt_reuse_and_shared_dependency_invalidation(check_case, monkeypatch):
    services, request = check_case
    two_checks(request)
    calls, executions = [], []
    def complete(task, payload, response_type):
        calls.append(task)
        assert payload["required_ids"] == ["response", "second"]
        return CheckSuite(programs=[NamedCheckProgram(name=name, python_source=SCRIPT, rationale="Measure behavior")
            for name in payload["required_ids"]], shared_files={"fixture.py": "value=1\n"})
    services.reasoner = SimpleNamespace(complete=complete)
    import openrse.execution.checks as checks
    original = checks._run_check
    def run(*args):
        executions.append(args[4]["observation"]["name"])
        return original(*args)
    monkeypatch.setattr(checks, "_run_check", run)
    assert len(verify_research(services, request, "intent")) == 2
    verify_research(services, request, "intent")
    assert len(calls) == 1 and executions == ["response", "second"]
    (request.directory / "research_checks/intent/shared/fixture.py").write_text("value=2\n")
    verify_research(services, request, "intent")
    assert len(calls) == 1 and executions == ["response", "second", "response", "second"]


@pytest.mark.parametrize("ids", [["response"], ["response", "second", "extra"]])
def test_suite_rejects_missing_or_extra_ids(check_case, ids):
    services, request = check_case
    two_checks(request)
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckSuite(programs=[
        NamedCheckProgram(name=name, python_source=SCRIPT, rationale="Observe") for name in ids]))
    result = verify_research(services, request, "intent")
    assert result[0].values["status"] == "error"
    assert "exactly" in result[0].summary
    assert not list((request.directory / "research_checks").rglob("receipt.json"))


def test_repair_only_failed_program_and_keep_successful_receipt(check_case, monkeypatch):
    services, request = check_case
    two_checks(request)
    tasks = []
    def complete(task, payload, response_type):
        tasks.append(task)
        if task.startswith("repair"):
            assert payload["input"]["observation"]["name"] == "second"
            return CheckProgram(python_source=SCRIPT, rationale="Repair execution only")
        return CheckSuite(programs=[
            NamedCheckProgram(name="response", python_source=SCRIPT, rationale="Measure"),
            NamedCheckProgram(name="second", python_source="raise RuntimeError('fixture typo')", rationale="Measure")])
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")
    assert tasks == ["resolve_intent_check", "repair_intent_check"]
    assert [r.values["checker_repairs"] for r in result] == [0, 1]
    assert result[0].values["records"][1]["observations"]["response"] == 3


def test_shared_syntax_error_is_repaired_with_same_criteria(check_case):
    services, request = check_case
    tasks = []
    def complete(task, payload, response_type):
        tasks.append(task)
        if task.startswith("repair"):
            assert payload["input"]["observation"]["criterion"] == "predict(3) == 6"
            return CheckProgram(python_source=SCRIPT, rationale="Fix shared syntax", shared_files={"fixture.py": "value=1\n"})
        return CheckSuite(programs=[NamedCheckProgram(name="response", python_source=SCRIPT, rationale="Measure")],
                          shared_files={"fixture.py": "def broken(\n"})
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"] and result[0].values["checker_repairs"] == 1
    assert len(tasks) == 2


def test_altered_checker_receipt_does_not_bypass_reexecution(check_case, monkeypatch):
    services, request = check_case
    verify_research(services, request, "intent")
    path = request.directory / "research_checks/intent/response/receipt.json"
    receipt = json.loads(path.read_text())
    receipt["records"][0]["observations"]["response"] = 900
    path.write_text(json.dumps(receipt))
    result = verify_research(services, request, "intent")
    assert result[0].values["records"][0]["observations"]["response"] == 6
    assert services.reasoner.calls == 1


@pytest.mark.parametrize("tamper", [None, "artifact", "plan", "deadline"])
def test_training_commit_resumes_without_training_or_rejects_changed_inputs(tmp_path, monkeypatch, tamper):
    import openrse.execution.checks as checks
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, plan, ctx = setup_case(store, worker)
        plan.details.observations = [ObservationSpec(name="actual", kind="mechanism", question="Observe trained model",
                                                    criterion="Inspect the actual trained checkpoint")]
        launches, observations = [], []
        original = execution.services.jobs.run
        def run(command, directory, **kwargs):
            if directory.name == "training":
                launches.append(str(directory))
            return original(command, directory, **kwargs)
        execution.services.jobs.run = run
        def observe(services, request, kind):
            observations.append(kind)
            assert (request.directory / "training.commit.json").is_file()
            if len(observations) == 1:
                raise KeyboardInterrupt()
            return []
        monkeypatch.setattr(checks, "verify_research", observe)
        with pytest.raises(KeyboardInterrupt):
            execution.run(plan, ctx)
        assert store.get("step:001:run_training")["status"] == "interrupted"
        assert not store.get("result:exp-001") and len(worker.implementations) == 1
        commit_path = tmp_path / "rounds/001/training.commit.json"
        commit = json.loads(commit_path.read_text())
        if tamper == "artifact":
            target = tmp_path / "rounds/001/artifacts" / next(iter(commit["artifacts"]))
            target.write_bytes(b"changed")
        elif tamper == "plan":
            plan.details.implementation_task += " different plan"
        elif tamper == "deadline":
            execution.services.jobs.ledger.clock = lambda: float("inf")
        if tamper:
            with pytest.raises((InterruptedStepError, ValueError, BudgetExceeded)):
                execution.run(plan, ctx)
        else:
            result = execution.run(plan, ctx)
            assert result.disposition == "measured" and result.metrics
            assert observations == ["mechanism", "mechanism"]
        assert len(launches) == 1 and len(worker.implementations) == 1


def test_minimum_agent_calls_reserve_and_release(tmp_path):
    config = AppConfig(scenario={"repository": tmp_path})
    with RunStore(tmp_path) as store:
        ledger = BudgetLedger(store, max_calls=20, max_calls_per_round=20)
        token = call_context.set({"round": "001"})
        try:
            limits = agent_limits(config, ledger, pending_groups=["mechanism"], purpose="implementation")
            assert limits["step_limit"] == 12
            for _ in range(12):
                ledger.record_call(0)
            assert agent_limits(config, ledger, purpose="check")["step_limit"] == 8
            for _ in range(5):
                ledger.record_call(0)
            with pytest.raises(BudgetExceeded) as stopped:
                agent_limits(config, ledger)
            assert stopped.value.scope == "minimum_agent_calls"
            assert ledger.snapshot()["calls"] == 17
        finally:
            call_context.reset(token)


@pytest.mark.parametrize("reason,expected", [("task_call_limit", ResearchCheckFailure),
    ("task_time_limit", ResearchCheckFailure), ("provider_error", CheckInterrupted), ("submission_validation", ResearchCheckFailure)])
def test_checker_stop_classification(check_case, reason, expected):
    services, _ = check_case
    def fail(*args):
        raise DelegatedTaskError(AgentTaskResult(task_id="check", status="failed",
            error="Stopped", diagnostics={"stop_reason": reason}))
    services.reasoner = SimpleNamespace(complete=fail)
    with pytest.raises(expected):
        _program(services, "resolve_mechanism_check", {})


def test_observer_timeout_with_inherited_pipe_in_unicode_directory(tmp_path):
    from openrse.runtime.environment import run_local_observer
    directory = tmp_path / "中文 path"
    directory.mkdir()
    script = directory / "spawn.py"
    script.write_text("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])\nprint('started',flush=True)\ntime.sleep(30)\n")
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_local_observer(sys.executable, [script], directory, 0.5)
    assert time.monotonic() - started < 20.5
    receipt = json.loads((directory / "observer-process.json").read_text())
    assert receipt["pid"] and receipt["termination_finished"] >= receipt["termination_started"]


@pytest.mark.skipif(os.name != "nt", reason="Windows pipe inheritance after the group leader exits")
def test_exited_parent_with_live_pipe_holder_has_bounded_cleanup(tmp_path):
    from openrse.runtime.environment import run_local_observer
    script, pid_file = tmp_path / "spawn.py", tmp_path / "child.pid"
    script.write_text("import subprocess,sys\nfrom pathlib import Path\n"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(15)'], stdout=sys.stdout, stderr=sys.stderr, creationflags=subprocess.CREATE_NO_WINDOW)\n"
        "Path('child.pid').write_text(str(child.pid))\n", encoding="utf-8")
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            run_local_observer(sys.executable, [script], tmp_path, 0.5)
        assert time.monotonic() - started < 10
        receipt = json.loads((tmp_path / "observer-process.json").read_text())
        assert "pipe_drain_timeout" in receipt
    finally:
        if pid_file.is_file():
            # Terminate only the known child started by this fixture.
            subprocess.run(["taskkill", "/PID", pid_file.read_text(), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW)


@pytest.mark.parametrize("interruptions", [1, 3])
def test_controller_resume_reaches_committed_training_and_finishes(tmp_path, monkeypatch, interruptions):
    from openrse.config import load_config
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.proposal.flow import ProposalModule
    from openrse.runtime.jobs import LocalJobRunner
    from test_execution_methods import PROJECT
    config = load_config(PROJECT / "configs/demo.yaml")
    config.scenario.source_mode = "source"
    config.budget.max_rounds = 1
    original_propose, original_run = ProposalModule.run, LocalJobRunner.run
    launches, checks = [], []
    def propose(self, ctx):
        plan = original_propose(self, ctx)
        plan.details.observations = [ObservationSpec(name="trained", kind="mechanism",
            question="Observe checkpoint", criterion="Use the trained candidate checkpoint")]
        return plan
    def run(self, command, directory, **kwargs):
        if directory.name == "training":
            launches.append(str(directory))
        return original_run(self, command, directory, **kwargs)
    def observe(services, request, kind):
        checks.append(kind)
        if len(checks) <= interruptions:
            raise CheckInterrupted("Settled provider interruption")
        return []
    monkeypatch.setattr(ProposalModule, "run", propose)
    monkeypatch.setattr(LocalJobRunner, "run", run)
    monkeypatch.setattr("openrse.execution.checks.verify_research", observe)
    # Skip only transport backoff; job receipt polling still needs real Windows waits.
    monkeypatch.setattr("openrse.workflow.time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))
    directory = tmp_path / "controller"
    if interruptions == 3:
        with pytest.raises(CheckInterrupted):
            ResearchOrchestrator(config, directory).run()
        with RunStore(directory) as store:
            assert store.get("status") == "interrupted" and not store.get("summary")
    summary = ResearchOrchestrator(config, directory).run()
    assert summary["controller_status"] == "completed"
    assert summary["candidate_experiments"]["evaluated"] == 1
    assert len(launches) == 2  # One baseline and one candidate, including resume.
    assert len(checks) == interruptions + 1


@pytest.mark.parametrize("role", ["repo_analyzer", "implementer"])
@pytest.mark.parametrize("executor", ["local", "docker"])
def test_coding_roles_receive_reachable_evidence_without_changing_workspace(tmp_path, role, executor):
    from test_reasoning_evidence import case
    from openrse.runtime.research_context import execution_context
    from openrse.runtime.environment import IsolatedEnvironment
    services, request, _, parent, candidate = case(tmp_path, executor=executor, kind="implementation")
    request.directory = candidate.parent
    if role == "repo_analyzer":
        request.output_dir = candidate.parent / "agents/analyze"
    context = execution_context(services, request, {"task": {}})
    facts = context["research_context"]
    assert facts["repository"] == ("/workspace" if executor == "docker" else str(candidate.resolve()))
    assert facts["receipt_excerpts"]["parent"]["training.json"]["text"]
    assert facts["missing_evidence"]
    if executor == "docker":
        inbox = candidate.parent / "inbox"
        inbox.mkdir()
        env = IsolatedEnvironment(candidate, inbox, role, 30, time.monotonic() + 60,
                                  evidence_mounts=context["_evidence_mounts"])
        assert all(not mount.writable and mount.host.exists()
                   for mount in env.mounts if mount.guest.startswith("/evidence/"))
    else:
        assert Path(facts["parent_artifacts"]["files"]["checkpoint.pt"]).is_file()


def test_named_resume_routes_nonterminal_checker_interruption(tmp_path, monkeypatch):
    from openrse.tasks import acceptance
    from test_public_acceptance import task_config, paid_fixture_call
    config = task_config("hstu")
    visits = []
    def run(self):
        visits.append(str(self.run_dir))
        with RunStore(self.run_dir) as store:
            store.set("config", self.config.model_dump(mode="json"))
            paid_fixture_call(store, self.config)
            if len(visits) == 1:
                store.set("status", "interrupted")
                raise CheckInterrupted("Settled provider error after training")
            summary = {"controller_status": "completed", "all_candidates_evaluated": True,
                "candidate_experiments": {"evaluated": self.config.budget.max_rounds}}
            store.finish_run(summary)
            return summary
    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    directory = tmp_path / "named"
    with pytest.raises(CheckInterrupted):
        acceptance.run_task("hstu", config, directory)
    before = json.loads((directory / "acceptance.json").read_text())
    resumed = acceptance.resume_task(directory)
    assert len(visits) == 2 and visits[0] == visits[1]
    assert resumed["budget"]["calls"] == before["budget"]["calls"] == 1
    assert resumed["budget"]["deadline"] == before["budget"]["deadline"]


def test_feedback_reserves_only_remaining_selected_methods(check_case):
    services, request = check_case
    services.config.methods.analyze_result = ["effect_analysis", "hypothesis_analysis", "segment_diagnostics"]
    services.config.methods.distill_experience = ["facts_only", "reflective_summary", "reusable_methods"]
    token = call_context.set({"step": "analyze_result", "instance": "hypothesis_analysis"})
    try:
        assert completion_groups(services.config, request, purpose="feedback") == [
            "distill_experience.reflective_summary", "distill_experience.reusable_methods"]
        call_context.set({"step": "distill_experience", "instance": "reusable_methods"})
        assert completion_groups(services.config, request, purpose="feedback") == []
    finally:
        call_context.reset(token)


@pytest.mark.parametrize("gpu", [False, True])
def test_local_observer_preserves_architecture_without_inheriting_task_secrets(tmp_path, monkeypatch, gpu):
    from openrse.runtime.environment import run_local_observer

    public = {"PROCESSOR_ARCHITECTURE": "AMD64", "PROCESSOR_ARCHITEW6432": "AMD64"}
    restricted = {"OPENRSE_API_KEY": "observer-test-secret", "OPENAI_API_KEY": "observer-test-secret",
                  "PYTHONPATH": "observer-test-pythonpath", "OPENRSE_INPUT": "observer-test-input"}
    for name, value in (public | restricted | {"CUDA_VISIBLE_DEVICES": "2"}).items():
        monkeypatch.setenv(name, value)
    script = "import json, os; print(json.dumps(dict(os.environ)))"
    launch_env = {}
    original_popen = subprocess.Popen

    def launch(*args, **kwargs):
        launch_env.update(kwargs["env"])
        return original_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)

    result = run_local_observer(sys.executable, ["-c", script], tmp_path, 10, gpu=gpu)

    assert result.returncode == 0, result.stderr
    observed = {name.upper(): value for name, value in json.loads(result.stdout).items()}
    assert all(launch_env[name] == value for name, value in public.items())
    assert observed["PROCESSOR_ARCHITECTURE"] == public["PROCESSOR_ARCHITECTURE"]
    # Windows removes the WOW64 variable when launching a native 64-bit process.
    if os.name != "nt" or "PROCESSOR_ARCHITEW6432" in observed:
        assert observed["PROCESSOR_ARCHITEW6432"] == public["PROCESSOR_ARCHITEW6432"]
    assert observed["CUDA_VISIBLE_DEVICES"] == ("2" if gpu else "")
    assert all(name not in observed for name in restricted)
