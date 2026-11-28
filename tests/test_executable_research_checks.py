"""Exercise real diagnostic programs; stub only the language-model response."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest

from openrse.contracts import (AppConfig, ArtifactBundle, ExperimentPlan, ExperimentResult, ObservationSpec,
                              PlanDetails, ProposalSpec, ResearchContext, ScenarioSpec)
from openrse.execution.interfaces import CandidateFailure, FrameworkFailure
from openrse.execution.checks import CheckProgram, verify_research


@pytest.fixture
def check_case(tmp_path):
    parent, candidate = tmp_path / "parent/workspace", tmp_path / "candidate/workspace"
    parent.mkdir(parents=True)
    candidate.mkdir(parents=True)
    (parent / "model.py").write_text("def predict(x): return x\n")
    (candidate / "model.py").write_text("def predict(x): return 2*x\n")
    scenario = ScenarioSpec(repository=parent, source_mode="source", python=sys.executable, protocol_id="test")
    champion = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
        protocol_id="test", code_version="parent", metrics={"mse": 1},
        artifacts=ArtifactBundle(workspace=parent))
    ctx = ResearchContext(run_dir=tmp_path, round_id="001", scenario=scenario, champion=champion)
    plan = ExperimentPlan(experiment_id="candidate", round_id="001", protocol_id="test",
        proposal=ProposalSpec(proposal_id="double", hypothesis="Double the model response", change_object="model",
                              expected_impact="Unmeasured", verification="predict(3) returns 6"),
        details=PlanDetails(implementation_task="Implement the stated response", observations=[
            ObservationSpec(name="response", kind="intent", question="Does the model double its input?",
                            criterion="predict(3) == 6")]))
    script = '''import json,runpy,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
actual=runpy.run_path(str(Path(p['candidate_source'])/'model.py'))['predict'](3)
print(json.dumps({'passed':actual==6,'summary':'Observed model response','observations':{'response':actual}}))
'''
    class Reasoner:
        calls = 0
        def complete(self, task, payload, response_type):
            self.calls += 1
            assert payload["input"]["phase"] == "before_training"
            assert payload["input"]["observer_environment"] == {"device": "cpu", "task_data_environment": False}
            return CheckProgram(python_source=script, rationale="Measure the declared input/output contract")
    services = SimpleNamespace(config=AppConfig(scenario=scenario), adapter=None, reasoner=Reasoner(), jobs=None)
    request = SimpleNamespace(ctx=ctx, plan=plan, workspace=candidate, directory=candidate.parent)
    return services, request


def test_actual_check_and_parent_control_are_run_and_cached(check_case):
    services, request = check_case
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"]
    assert [r["observations"]["response"] for r in result[0].values["records"]] == [6, 3]
    verify_research(services, request, "intent")
    assert services.reasoner.calls == 1


def test_hstu_source_mechanism_runs_shared_observer_and_parent_control(check_case, monkeypatch):
    from openrse.contracts import TrainingResult
    from openrse.execution.interfaces import TrainingInput
    from openrse.execution.methods import MechanismVerificationMethod, RunTrainingMethod
    from openrse.tasks import get_adapter

    services, request = check_case
    request.ctx.scenario.adapter = "hstu"
    adapter = get_adapter("hstu")
    adapter.scenario = request.ctx.scenario
    services.adapter = adapter
    observation = request.plan.details.observations[0]
    observation.kind = "mechanism"
    observation.capability = "cpu_mechanism"
    observation.inputs = ["candidate_source", "parent_source", "synthetic_inputs"]
    observation.comparison = "change"
    observation.parent_behavior = "predict(3) returns 3"
    observation.candidate_behavior = "predict(3) returns 6"
    artifacts = request.directory / "artifacts"
    artifacts.mkdir()
    training_request = TrainingInput(request.ctx, request.plan, request.workspace, artifacts, request.directory)

    # The old hook must not silently accept a source study as a settings-only check.
    with pytest.raises(ValueError, match="execution.research_checks"):
        adapter.verify_mechanism(training_request)

    def complete(task, payload, response_type):
        assert payload["input"]["phase"] == "after_training"
        return CheckProgram(python_source='''import json,runpy,sys
from pathlib import Path
packet=json.loads(Path(sys.argv[1]).read_text())
actual=runpy.run_path(str(Path(packet['candidate_source'])/'model.py'))['predict'](3)
print(json.dumps({'passed':actual==6,'summary':'Measured response','observations':{'response':actual}}))
''', rationale="Compare the executed candidate response with the unchanged parent")

    services.reasoner = SimpleNamespace(complete=complete)
    monkeypatch.setattr(RunTrainingMethod, "__call__", lambda self, req: TrainingResult(log="training.log"))
    result = MechanismVerificationMethod(services)(training_request)
    assert result.log == "training.log"
    assert result.mechanism_checks[0].values["passed"]
    records = result.mechanism_checks[0].values["records"]
    assert [record["observations"]["response"] for record in records] == [6, 3]


def test_unrelated_diff_does_not_pass_intent(check_case):
    services, request = check_case
    (request.workspace / "model.py").write_text("# unrelated change\ndef predict(x): return x\n")
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"] is False
    assert result[0].values["status"] == "failed"


def test_constant_pass_is_rejected_by_parent_control(check_case):
    services, request = check_case
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckProgram(
        python_source="import json; print(json.dumps(dict(passed=True, summary='claim', observations={'value':1})))",
        rationale="Invalid constant success"))
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"] is False
    assert result[0].values["status"] == "failed"


def test_frozen_invariance_preserves_parent_behavior(check_case):
    services, request = check_case
    request.plan.details.observations[0] = ObservationSpec(name="finite", kind="intent",
        question="Is the output finite?", criterion="The actual prediction is finite", capability="cpu_intent",
        comparison="invariance", inputs=["candidate_source", "synthetic_inputs"])
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckProgram(python_source='''import json,runpy,sys,math
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
actual=runpy.run_path(str(Path(p['candidate_source'])/'model.py'))['predict'](3)
print(json.dumps(dict(passed=math.isfinite(actual),summary='Finite actual response',observations={'response':actual})))
''', rationale="The existing invariant must hold", contrastive=False))
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"]
    assert len(result[0].values["records"]) == 1


def test_executor_uses_frozen_comparison_instead_of_generated_default(check_case):
    services, request = check_case
    item = request.plan.details.observations[0]
    item.capability, item.comparison = "cpu_intent", "invariance"
    item.inputs = ["candidate_source", "synthetic_inputs"]
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"] and len(result[0].values["records"]) == 1


def test_generated_false_cannot_disable_frozen_negative_control(check_case):
    services, request = check_case
    item = request.plan.details.observations[0]
    item.capability, item.comparison = "cpu_intent", "change"
    item.inputs = ["candidate_source", "parent_source", "synthetic_inputs"]
    item.parent_behavior, item.candidate_behavior = "Original response", "Doubled response"
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckProgram(
        python_source="import json; print(json.dumps(dict(passed=True,summary='Always passes',observations={'value':1})))",
        rationale="Incorrect generated comparison", contrastive=False))
    result = verify_research(services, request, "intent")
    assert result[0].values["passed"] is False
    assert result[0].values["status"] == "failed"


def test_native_observation_is_deferred_to_its_data_capable_executor(check_case):
    from openrse.contracts import ParentRankingControl
    from openrse.tasks.tiger.adapter import TigerTaskAdapter
    services, request = check_case
    services.adapter = TigerTaskAdapter()
    request.ctx.scenario.adapter = "tiger"
    request.plan.details.parent_ranking_control = ParentRankingControl(parameters={"mode": "parent"}, user_count=20)
    request.plan.details.observations = [ObservationSpec(name="parent", kind="intent", question="Reproduce parent rankings",
        criterion="Neutral parameters reproduce all 20 rankings", capability="parent_ranking",
        comparison="invariance", inputs=["validation_histories", "parent_predictions"])]
    assert verify_research(services, request, "intent") == []
    assert services.reasoner.calls == 0


def test_check_must_not_modify_source(check_case):
    services, request = check_case
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckProgram(python_source='''import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text()); (Path(p['candidate_source'])/'added.py').write_text('pass')
print(json.dumps(dict(passed=True,summary='claim',observations={'changed':True})))
''', rationale="Invalid mutation", contrastive=False))
    with pytest.raises(ValueError, match="changed source"):
        verify_research(services, request, "intent")


def test_broken_checker_is_repaired_without_changing_candidate(check_case):
    services, request = check_case
    original = services.reasoner
    calls = []
    def complete(task, payload, response_type):
        calls.append(task)
        if len(calls) == 1:
            return CheckProgram(python_source="raise RuntimeError('broken observer')", rationale="Broken checker")
        assert payload["input"]["observation"]["criterion"] == "predict(3) == 6"
        return original.complete(task, payload, response_type)
    services.reasoner = SimpleNamespace(complete=complete)
    source = (request.workspace / "model.py").read_bytes()
    result = verify_research(services, request, "intent")
    assert result[0].values["checker_repairs"] == 1
    assert calls == ["resolve_intent_check", "repair_intent_check"]
    assert (request.workspace / "model.py").read_bytes() == source


def test_checker_failure_is_not_a_candidate_retraining_request(check_case):
    services, request = check_case
    calls = []
    def complete(*args):
        calls.append(args[0])
        return CheckProgram(python_source="raise RuntimeError('broken observer')", rationale="Broken checker")
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "intent")
    assert result[0].values["status"] == "error"
    assert "not retrained" in result[0].summary
    assert len(calls) == 3
    assert verify_research(services, request, "intent")[0].values["status"] == "error"
    assert len(calls) == 3  # Resume does not grant additional repair calls.


def test_checker_cache_is_bound_to_source_contents(check_case):
    services, request = check_case
    verify_research(services, request, "intent")
    (request.workspace / "model.py").write_text("def predict(x): return 3*x\n")
    with pytest.raises(ValueError, match="inputs changed"):
        verify_research(services, request, "intent")


def test_checker_cache_is_bound_to_artifact_contents(check_case):
    services, request = check_case
    artifacts = request.directory / "artifacts"
    artifacts.mkdir()
    (artifacts / "checkpoint.json").write_text('{"weight":2}')
    verify_research(services, request, "intent")
    (artifacts / "checkpoint.json").write_text('{"weight":3}')
    with pytest.raises(ValueError, match="inputs changed"):
        verify_research(services, request, "intent")


@pytest.mark.parametrize("during_repair", [False, True])
def test_checker_agent_handoff_failure_never_requests_retraining(check_case, during_repair):
    from openrse.contracts import AgentTaskResult
    from openrse.runtime.submission import DelegatedTaskError
    services, request = check_case
    calls = []
    def complete(task, *args):
        calls.append(task)
        if during_repair and len(calls) == 1:
            return CheckProgram(python_source="raise RuntimeError('broken checker')", rationale="Broken checker")
        raise DelegatedTaskError(AgentTaskResult(task_id="check", status="failed", error="Invalid checker output"))
    services.reasoner = SimpleNamespace(complete=complete)
    result = verify_research(services, request, "mechanism")
    assert result[0].values["status"] == "error"
    assert len(calls) == (2 if during_repair else 1)


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_checker_artifact_maps_read_actual_candidate_and_parent_weights(check_case, monkeypatch, executor):
    services, request = check_case
    request.ctx.scenario.executor = executor
    parent = request.ctx.champion.artifacts.workspace
    for source, value in ((request.workspace, 6), (parent, 3)):
        artifacts = source.parent / "artifacts"
        artifacts.mkdir()
        (artifacts / "checkpoint.pt").write_text(str(value))
        (artifacts / "truth.npz").write_bytes(b"formal targets")
    script = '''import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
assert 'truth.npz' not in p['candidate_artifact_files']
actual=int(Path(p['candidate_artifact_files']['checkpoint.pt']).read_text())
print(json.dumps({'passed':actual==6,'summary':'Observed checkpoint','observations':{'weight':actual}}))
'''
    def complete(task, payload, response_type):
        assert set(payload["input"]["candidate_artifact_files"]) == {"checkpoint.pt"}
        return CheckProgram(python_source=script, rationale="Read the measured candidate and parent checkpoint")
    services.reasoner = SimpleNamespace(complete=complete)
    if executor == "docker":
        # Validate guest path resolution against actual read-only mount sources;
        # this test does not launch Docker or require an image.
        def run_isolated(argv, mounts, **kwargs):
            mounted = {mount.guest: mount for mount in mounts}
            packet = json.loads(mounted["/check-input.json"].host.read_text())
            assert all(not mount.writable for mount in mounts)
            for label in ("candidate", "parent"):
                files = packet[label + "_artifact_files"]
                assert files == {"checkpoint.pt": f"/{label}_artifacts/checkpoint.pt"}
            actual = int((mounted["/candidate_artifacts"].host / "checkpoint.pt").read_text())
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({
                "passed": actual == 6, "summary": "Observed checkpoint", "observations": {"weight": actual}}))
        monkeypatch.setattr("openrse.runtime.isolation.run_isolated", run_isolated)
    result = verify_research(services, request, "mechanism")
    assert result[0].values["passed"]
    assert [record["observations"]["weight"] for record in result[0].values["records"]] == [6, 3]


def test_repository_advisory_does_not_prejudge_current_observation(check_case):
    services, request = check_case
    services.store = SimpleNamespace(get=lambda key, default=None:
        {"response": "Same seed reset reproduces dropout masks"}
        if key.startswith("research_observation_issues:") else default)
    result = verify_research(services, request, "intent")
    assert result[0].values["status"] == "passed"
    assert result[0].values["passed"] is True
    assert services.reasoner.calls == 1
    packet = json.loads((request.directory / "research_checks/intent/response/checker-0/candidate.input.json").read_text())
    assert packet["advisories"][0]["message"] == "Same seed reset reproduces dropout masks"
    assert packet["advisories"][0]["current_source_sha256"] == result[0].values["source"]["candidate"]
    assert Path(result[0].evidence[0]).is_file()


def test_invalid_generated_shared_path_records_checker_error(check_case):
    services, request = check_case
    services.reasoner = SimpleNamespace(complete=lambda *a: CheckProgram(
        python_source="print('unused')", rationale="Invalid shared path",
        shared_files={"../outside.py":"pass"}))
    result = verify_research(services, request, "intent")
    assert result[0].values["status"] == "error"
    assert not (request.directory / "research_checks/outside.py").exists()
