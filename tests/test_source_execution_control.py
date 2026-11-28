"""Regression tests for the source execution controller, using real command receipts."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openrse.contracts import AgentTaskResult, ResearchContext
from openrse.execution import ExecutionModule
from openrse.execution.methods import feasibility
from openrse.execution.methods import register_methods
from openrse.methods import MethodRegistry
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.budget import BudgetExceeded
from openrse.store import RunStore
from openrse.runtime.workspace import source_digest
from test_execution_methods import PROJECT, load_config, plan, services


class SourceWorker:
    def __init__(self, finding=None):
        self.finding = finding
        self.implementations = []

    def run(self, request):
        result = AgentTaskResult(task_id=request.task_id, status="success")
        if request.role == "repo_analyzer":
            finding = self.finding(request) if callable(self.finding) else self.finding
            result.data = finding or {"result": {"decision": "ready", "summary": "Entry is editable",
                                                       "evidence": ["model.json"], "blockers": [],
                                                       "required_plan_changes": []}}
        else:
            self.implementations.append(request)
            rate = 0.08 if request.context["previous_failure"] else 0.06
            path = request.workspace / "model.json"
            path.write_text(json.dumps(json.loads(path.read_text()) | {"learning_rate": rate}))
        return result


def setup_case(store, worker):
    config = load_config(PROJECT / "configs/demo.yaml")
    config.scenario.source_mode = "source"
    # These fixtures exercise historical tiny-budget retry behavior explicitly.
    config.budget.min_agent_calls = 1
    config.budget.completion_reserve_ratio = 0.0
    shared = replace(services(config, store), runner=worker)
    return (ExecutionModule(shared, register_methods(MethodRegistry())), plan(config),
            ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario))


def test_historical_blocking_finding_remains_readable_without_reentering_new_request_gate():
    archived = AgentTaskResult(task_id="historical-analysis", status="success",
        data={"files": ["model.json"], "details": {
            "blocking_finding": {"expected_result": "validator rejects target"}}})
    report = feasibility(archived, required=True)
    assert report.decision == "infeasible"
    assert "validator rejects target" in report.summary
    assert report.blockers == [] and report.blocking_evidence == []


@pytest.mark.parametrize("assessment,expected", [
    ({"status": "mismatch", "summary": "Only the scoring head changes, not features", "evidence": ["model.json"]}, "mismatch"),
    ({"status": "consistent", "summary": "Unsubstantiated claim", "evidence": ["absent.py"]}, "unverified"),
    ({"status": {"invalid": True}, "evidence": ["model.json"]}, "unverified"),
    ({}, "unverified"),
])
def test_method_alignment_is_feedback_not_a_training_or_scoring_gate(tmp_path, assessment, expected):
    from openrse.evolution.interfaces import EvidenceInput
    from openrse.evolution.methods import ProcessFeedbackEvidence

    calls = []
    def inspect(request):
        calls.append(request.role)
        assert request.context["method_requirements"]["method"] == "feature_plan"
        return {"result": {"decision": "ready", "summary": "Can execute under the protocol",
            "evidence": ["model.json"], "blockers": [], "required_plan_changes": [], "method_alignment": assessment}}

    worker = SourceWorker(inspect)
    with RunStore(tmp_path) as store:
        execution, proposal, ctx = setup_case(store, worker)
        execution.services.config.methods.build_plan = "feature_plan"
        frozen = proposal.model_dump(mode="json")
        result = execution.run(proposal, ctx)
        assert result.disposition == "measured" and result.metrics and result.checks_passed
        assert result.attempts[-1].evidence["method_alignment"]["status"] == expected
        if expected == "mismatch":
            assert result.attempts[-1].evidence["method_alignment"]["verified_references"]
        feedback = ProcessFeedbackEvidence(execution.services)(EvidenceInput(ctx, result))
        row = next(row for row in feedback.process if row.values.get("source") == "method_alignment")
        assert row.values["status"] == expected
        assert proposal.model_dump(mode="json") == frozen
        assert execution.run(proposal, ctx) == result
        assert calls == ["repo_analyzer"] and len(worker.implementations) == 1


def hard_constraint_finding(request, identifier, summary, blockers, changes, facts):
    """Write an actual local check receipt, then bind the negative handoff to it."""
    request.output_dir.mkdir(parents=True, exist_ok=True)
    proof = request.output_dir / "execution-constraint-check.json"
    proof.write_text(json.dumps(facts), encoding="utf-8")
    assert identifier in request.context["experiment_purpose"]["hard_constraints"]
    return {"files": ["model.json"], "result": {
        "decision": "infeasible", "summary": summary, "evidence": ["model.json"],
        "blockers": blockers, "required_plan_changes": changes,
        "blocking_evidence": [{"blocker_index": index, "constraint_id": identifier,
            "summary": blocker, "evidence": [proof.name]} for index, blocker in enumerate(blockers)]}}


def test_infeasible_plan_settles_once_and_reaches_next_round(tmp_path):
    missing = tmp_path / "unavailable-input.json"
    summary = "Required task input is absent"

    def inspect_input(request):
        configured = request.context["experiment_purpose"]["hard_constraints"]["inputs.required"]["value"]
        assert configured == str(missing) and not missing.exists()
        return hard_constraint_finding(request, "inputs.required", summary,
            ["The required input manifest is unavailable to training"], [],
            {"required_input": configured, "exists": missing.exists()})

    worker = SourceWorker(inspect_input)
    with RunStore(tmp_path) as store:
        execution, candidate, ctx = setup_case(store, worker)
        ctx.scenario.task_manifest = missing
        candidate.constraints.append("Training requires the configured task input manifest.")
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        calls = []

        def propose(context):
            calls.append(context.round_id)
            assert len(calls) == 1, "Stage 02 must never re-enter stage 01"
            return candidate

        for _ in range(2):
            result = controller._research_trial(store, execution.services.jobs.ledger,
                                                SimpleNamespace(run=propose), execution, ctx)
            assert result.disposition == "infeasible"
        following = controller._context(store, "002")
        assert following.previous_trial.experiment_id == candidate.experiment_id
        assert following.previous_trial.diagnostic["feasibility"] == summary
        assert calls == ["001"] and not worker.implementations
        assert not any(e["kind"] == "plan_revision" for e in store.events())


def test_required_plan_changes_block_execution_and_survive_next_round(tmp_path):
    from openrse.evolution.interfaces import EvidenceInput
    from openrse.evolution.methods import ProcessFeedbackEvidence

    blockers = ["The frozen implementation requires editing protected train.py"]
    changes = ["In the next research plan restrict changes to the permitted model.json parameter"]
    summary = "Frozen source change exceeds the task's edit permissions"

    def inspect_permissions(request):
        protected = request.workspace / "train.py"
        permissions = request.context["experiment_purpose"]["hard_constraints"]["task.permissions"]["value"]
        editable = permissions["editable"]
        assert protected.is_file() and editable == ["model.json"]
        assert "train.py" in request.context["plan"]["details"]["implementation_task"]
        return hard_constraint_finding(request, "task.permissions", summary, blockers, changes,
            {"requested_change": protected.name, "exists": protected.is_file(),
             "editable_paths": editable, "allowed": False})

    worker = SourceWorker(inspect_permissions)
    with RunStore(tmp_path) as store:
        execution, candidate, ctx = setup_case(store, worker)
        ctx.scenario.editable_paths = ["model.json"]
        candidate.details.implementation_task = "Modify protected train.py to change optimizer behavior."
        before = candidate.model_dump(mode="json")
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        execution.implementation.method = lambda _: pytest.fail("Blocked plan must not be implemented")
        execution.training.method = lambda _: pytest.fail("Blocked plan must not be trained")
        result = controller._research_trial(store, execution.services.jobs.ledger,
            SimpleNamespace(run=lambda _: candidate), execution, ctx)
        assert result.disposition == "infeasible" and result.stage == "analyze_repository"
        assert not result.metrics and not worker.implementations
        assert result.attempts[-1].evidence["blockers"] == blockers
        assert result.attempts[-1].evidence["required_plan_changes"] == changes
        evolution = ProcessFeedbackEvidence(execution.services)(EvidenceInput(ctx, result)).model_dump(mode="json")
        assert evolution["result"]["attempts"][-1]["evidence"]["required_plan_changes"] == changes
        following = controller._context(store, "002")
        assert following.previous_trial.diagnostic["blockers"] == blockers
        assert following.previous_trial.diagnostic["required_plan_changes"] == changes
        assert following.previous_trial.diagnostic["feasibility"] == summary
        assert candidate.model_dump(mode="json") == before
        assert store.get("execution_plan:exp-001")["details"] == before["details"]
        assert not any(event["kind"] == "plan_revision" for event in store.events())


def test_resume_uses_already_active_historical_revision(tmp_path):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, original, ctx = setup_case(store, worker)
        revised = original.model_copy(update={"experiment_id": "exp-001-r1", "revises": "exp-001"})
        measured = execution.run(revised, ctx)
        store.set("round:001:active_plan", revised.experiment_id)
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        planner = SimpleNamespace(run=lambda _: pytest.fail("Already executed a historical plan"))
        result = controller._research_trial(store, execution.services.jobs.ledger, planner, execution, ctx)
        assert result == measured
        assert store.get("round:001:observation")["experiment_id"] == revised.experiment_id
        assert len(worker.implementations) == 1


def test_old_request_for_an_unissued_revision_cannot_reenter_proposal(tmp_path):
    worker = SourceWorker({"result": {"decision": "revise_plan", "summary": "Target field is absent",
                                      "evidence": ["model.json"]}})
    with RunStore(tmp_path) as store:
        execution, candidate, ctx = setup_case(store, worker)
        result = execution.run(candidate, ctx).model_dump(mode="json")
        result["disposition"] = result["attempts"][-1]["outcome"] = "revise_plan"
        store.set("result:exp-001", result)
        store.set("round:001:active_plan", candidate.experiment_id)
        store.set("plan_revision:001:1", {"source": candidate.experiment_id, "reason": "Old transition"})
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        planner = SimpleNamespace(run=lambda _: pytest.fail("Must not resume old backward transition"))
        restored = controller._research_trial(store, execution.services.jobs.ledger, planner, execution, ctx)
        assert restored.status == "failed" and restored.experiment_id == candidate.experiment_id
        assert store.get("result:exp-001") == result and not worker.implementations
        assert store.get("execution_plan:exp-001-r1") is None


def test_legacy_mid_execution_resumes_revision_without_planning(tmp_path):
    worker = SourceWorker({"result": {"decision": "revise_plan", "summary": "Missing source field",
                                      "evidence": ["model.json"]}})
    with RunStore(tmp_path) as store:
        execution, original, ctx = setup_case(store, worker)
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        blocked = execution.run(original, ctx)
        historical = blocked.model_dump(mode="json")
        historical["disposition"] = historical["attempts"][-1]["outcome"] = "revise_plan"
        store.set("result:exp-001", historical)
        store.set("plan_revision:001:1", {"source": original.experiment_id, "reason": "Missing source field"})
        revised = original.model_copy(update={"experiment_id": "exp-001-r1", "revises": "exp-001"})
        store.set("round:001:active_plan", revised.experiment_id)
        store.set("execution_plan:exp-001-r1", revised.model_dump(mode="json"))
        worker.finding = None

        def resume(plan, restored):
            assert restored.previous_trial.disposition == "revise_plan"
            assert restored.plan_revision == 1 and restored.revision_of == original.experiment_id
            return execution.run(plan, restored)

        planner = SimpleNamespace(run=lambda _: pytest.fail("Already issued a historical plan"))
        result = controller._research_trial(store, execution.services.jobs.ledger, planner,
                                             SimpleNamespace(run=resume), ctx)
        assert result.experiment_id == revised.experiment_id and result.disposition == "measured"
        assert len(worker.implementations) == 1


def test_interrupted_analysis_retries_with_its_log_and_reuses_successful_handoff(tmp_path):
    class InterruptedAnalyzer(SourceWorker):
        def __init__(self):
            super().__init__()
            self.analyses = []

        def run(self, request):
            if request.role == "repo_analyzer":
                self.analyses.append(request)
                if len(self.analyses) == 1:
                    request.output_dir.mkdir(parents=True)
                    path = request.output_dir / "trajectory.json"
                    path.write_text(json.dumps({"messages": [{"role": "tool", "content": "observed model.json"}]}))
                    return AgentTaskResult(task_id=request.task_id, status="failed", trajectory=path,
                                           diagnostics={"termination": "LimitsExceeded"})
            return super().run(request)

    worker = InterruptedAnalyzer()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        result = execution.run(proposal, context)
        assert result.disposition == "measured", result.error
        first, last = result.attempts
        assert first.stage == "analyze_repository" and first.outcome == "repair"
        assert last.evidence["repository_scope"] == "001::attempt-2"
        assert worker.analyses[1].context["previous_analysis_failure"]["last_checks"] == ["observed model.json"]
        assert len(worker.implementations) == 1
        assert execution.run(proposal, context) == result and len(worker.analyses) == 2


@pytest.mark.parametrize("submits", [True, False])
def test_small_shared_window_finishes_analysis_repair_or_stops_before_another_attempt(tmp_path, submits):
    class WindowWorker(SourceWorker):
        def __init__(self):
            super().__init__()
            self.windows = []

        def run(self, request):
            self.windows.append((request.role, request.step_limit))
            for _ in range(request.step_limit):
                self.ledger.check()
                self.ledger.record_call(0.0)
            if request.role == "repo_analyzer" and (len(self.windows) == 1 or not submits):
                request.output_dir.mkdir(parents=True)
                path = request.output_dir / "trajectory.json"
                path.write_text(json.dumps({"messages": [{"role": "tool", "content": "observed model.json"}]}))
                return AgentTaskResult(task_id=request.task_id, status="failed", trajectory=path,
                    diagnostics={"termination": "LimitsExceeded", "stop_reason": "task_call_limit",
                                 "calls": request.step_limit, "attempts": []})
            if request.role == "repo_analyzer":
                assert request.context["previous_analysis_failure"]["last_checks"] == ["observed model.json"]
            return super().run(request)

    worker = WindowWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        worker.ledger = execution.services.jobs.ledger
        worker.ledger.max_calls = 12
        if not submits:
            with pytest.raises(BudgetExceeded, match="Insufficient model calls to retry"):
                execution.run(proposal, context)
        result = execution.run(proposal, context)
        assert worker.windows[:2] == [("repo_analyzer", 5), ("repo_analyzer", 6)]
        assert len(result.attempts) == 2
        if submits:
            assert result.disposition == "measured", result.error
            assert worker.windows[2:] == [("implementer", 1)] and worker.ledger.remaining_calls() == 0
        else:
            assert result.disposition == "budget_exhausted" and worker.ledger.remaining_calls() == 1
            assert len(worker.windows) == 2
            assert result.attempts[-1].evidence["failure"]["last_checks"] == ["observed model.json"]
            assert result.attempts[-1].evidence["failure"]["handoff"]["stop_reason"] == "task_call_limit"
            assert "Insufficient model calls" in result.attempts[-1].evidence["retry_stop"]
        assert execution.run(proposal, context) == result


def test_training_failure_returns_logs_and_retrains_a_separate_workspace(tmp_path):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        adapter = execution.services.adapter
        original = adapter.training_command

        def train(scenario, plan, workspace, artifacts):
            command = original(scenario, plan, workspace, artifacts)
            if json.loads((workspace / "model.json").read_text())["learning_rate"] == 0.06:
                command.argv = [command.argv[0], "-c", "raise ValueError('invalid tensor width')"]
            return command

        adapter.training_command = train
        result = execution.run(proposal, context)
        assert result.disposition == "measured" and result.metrics
        failed, passed = result.attempts
        assert failed.outcome == "repair" and failed.stage == "run_training"
        assert failed.workspace != passed.workspace
        assert source_digest(failed.workspace) == failed.code_version != result.evaluated_code_version
        feedback = worker.implementations[1].context["previous_failure"]
        assert feedback["failure"]["exit_code"] != 0 and "invalid tensor width" in feedback["failure"]["excerpt"]
        assert execution.run(proposal, context) == result
        assert len(worker.implementations) == 2


def test_cached_unfunded_analysis_stops_controller_without_spending_last_call(tmp_path):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        ledger = worker.ledger = execution.services.jobs.ledger
        ledger.max_calls = 1
        with pytest.raises(BudgetExceeded, match="repository analysis and implementation"):
            execution.run(proposal, context)
        result = execution.run(proposal, context)
        assert result.disposition == "budget_exhausted" and len(result.attempts) == 1
        planner = SimpleNamespace(run=lambda ctx: proposal)
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        with pytest.raises(BudgetExceeded, match="repository analysis and implementation"):
            controller._research_trial(store, ledger, planner, execution, context)
        assert store.get("round:001:observation")["disposition"] == "budget_exhausted"
        assert ledger.remaining_calls() == 1 and not worker.implementations


def test_full_analysis_and_selected_probe_respect_actual_downstream_calls(tmp_path):
    from openrse.execution.methods import agent_limits

    with RunStore(tmp_path) as store:
        worker = SourceWorker()
        execution, _, context = setup_case(store, worker)
        worker.ledger = execution.services.jobs.ledger
        config = execution.services.config
        worker.ledger.max_calls = 2 * config.agent_step_limit + 1
        for retry in (False, True):
            limits = agent_limits(execution.services, context.scenario, analyze=True, retry=retry)
            assert limits["step_limit"] == config.agent_step_limit
        worker.ledger.max_calls = 1
        limits = agent_limits(execution.services, context.scenario, analyze=True, needs_implementation=False)
        assert limits["step_limit"] == 1


def test_duplicate_unsubmitted_checks_stop_without_claiming_the_plan_is_infeasible(tmp_path):
    class ListingWorker(SourceWorker):
        def run(self, request):
            request.output_dir.mkdir(parents=True)
            trajectory = request.output_dir / "trajectory.json"
            trajectory.write_text(json.dumps({"messages": [{"role": "tool", "content": "model.json"}]}))
            return AgentTaskResult(task_id=request.task_id, status="failed", trajectory=trajectory,
                diagnostics={"termination": "LimitsExceeded", "stop_reason": "task_call_limit",
                             "attempts": [], "calls": request.step_limit})

    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, ListingWorker())
        result = execution.run(proposal, context)
        assert result.disposition == "failed" and len(result.attempts) == 2
        assert all(a.evidence["failure"]["last_checks"] == ["model.json"] for a in result.attempts)


def test_budget_interruption_settles_failed_candidate_locally(tmp_path):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        def stop(request):
            (request.workspace / "model.json").write_text('{"learning_rate":0.09}')
            raise BudgetExceeded("Model call budget exhausted")
        execution.implementation.method = stop
        with pytest.raises(BudgetExceeded):
            execution.run(proposal, context)
        result = execution.run(proposal, context)
        assert result.disposition == "budget_exhausted" and result.stage == "implement_and_check"
        assert result.code_version != result.parent_code_version and not result.metrics
        assert not result.evaluated_code_version


def test_budget_after_measurement_preserves_promotable_result(tmp_path):
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, SourceWorker())

        def stop(request):
            raise BudgetExceeded("Model call budget exhausted during interpretation")

        execution.analysis.method = stop
        result = execution.run(proposal, context)
        assert result.disposition == "measured" and result.metrics
        assert result.analysis_status == "unavailable" and result.evaluated_code_version == result.code_version
        assert store.get("measurement:exp-001:1")["metrics"] == result.metrics
        assert execution.run(proposal, context) == result


def test_missing_segment_metadata_is_feedback_not_an_experiment_failure(tmp_path):
    from openrse.execution.methods import SegmentDiagnosticsMethod
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, SourceWorker())
        execution.analysis.method = SegmentDiagnosticsMethod(execution.services)
        result = execution.run(proposal, context)
        assert result.disposition == "measured" and result.metrics
        assert result.analysis_status == "complete"
        assert result.analysis.feedback[0].values["status"] == "unavailable"
        assert store.get("measurement:exp-001:1")["metrics"] == result.metrics
        assert execution.run(proposal, context) == result


def test_blocking_decision_requires_an_existing_local_reference(tmp_path):
    worker = SourceWorker({"result": {"decision": "infeasible", "summary": "Missing event input",
        "evidence": ["model.json"], "blockers": ["The required input cannot be read"],
        "required_plan_changes": [], "blocking_evidence": [{"blocker_index": 0,
            "constraint_id": "inputs.required", "summary": "Local check could not read the task input",
            "evidence": ["nonexistent-file.csv"]}]}})
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        result = execution.run(proposal, context)
        assert result.disposition == "framework_error" and not worker.implementations
        assert "missing_blocker_evidence" in result.error


@pytest.mark.parametrize("fixed_checkpoint", [False, True])
def test_formal_implementation_selection_reuses_only_measured_probe_source(tmp_path, fixed_checkpoint):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        execution.services.config.probe_selection = "implementation"
        if fixed_checkpoint:
            execution.services.adapter.default_training_mode = "fixed_checkpoint"
        probe = proposal.model_copy(update={"kind": "probe", "experiment_id": "probe-001-0"})
        tested = execution.run(probe, context)
        store.set("research_observation_issues:" + probe.experiment_id,
                  {"short-training-question": "Evidence was unavailable during the short probe"})
        worker.run = lambda _: pytest.fail("Measured source handoff must not re-explore or reimplement identical source")
        formal = proposal.model_copy(update={"probe_experiment_id": probe.experiment_id,
                                           "probe_code_version": tested.evaluated_code_version})
        if fixed_checkpoint:
            from openrse.contracts import ExecutionSpec
            formal.details = formal.details.model_copy(update={"execution": ExecutionSpec(initialization="pretrained")})
        result = execution.run(formal, context)
        assert result.disposition == "measured" and len(worker.implementations) == 1
        assert not result.attempts[0].evidence.get("observation_issues"), "Formal inputs need a fresh observation"
        assert result.evaluated_code_version == tested.code_version
        assert result.artifacts.workspace != tested.artifacts.workspace
        assert result.attempts[0].evidence["training"]["log"] != tested.attempts[0].evidence["training"]["log"]
        bad = formal.model_copy(update={"experiment_id": "bad-probe-reuse", "probe_code_version": "mismatch"})
        assert execution.run(bad, context).disposition == "framework_error"

@pytest.mark.parametrize("stage", ["training_command", "validation_command"])
def test_trusted_protocol_failure_is_never_sent_back_for_source_repair(tmp_path, stage):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        adapter = execution.services.adapter
        adapter.trusted_failure_codes = True
        original = getattr(adapter, stage)
        def invalid_protocol(*args):
            command = original(*args)
            command.argv = [command.argv[0], "-c", "print('protocol input checksum mismatch'); raise SystemExit(70)"]
            return command
        setattr(adapter, stage, invalid_protocol)
        result = execution.run(proposal, context)
        assert result.disposition == "framework_error" and not result.metrics
        assert len(worker.implementations) == len(result.attempts) == 1
        assert result.attempts[0].evidence["failure"]["exit_code"] == 70
        assert "protocol input checksum mismatch" in result.error
