"""Budget causes survive delegated execution, phase cancellation and cached resume."""
from types import SimpleNamespace

import pytest

from openrse.contracts import AgentTaskResult
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.budget import BudgetExceeded
from openrse.runtime.submission import DelegatedBudgetExceeded
from openrse.store import RunStore
from test_source_execution_control import SourceWorker, setup_case


@pytest.mark.parametrize("scope", ["round_calls", "task_calls", "known_cost", "deadline"])
def test_delegated_budget_cause_survives_execution_and_cached_resume(tmp_path, scope):
    worker = SourceWorker()
    with RunStore(tmp_path) as store:
        execution, proposal, context = setup_case(store, worker)
        calls = []

        def stop(request):
            calls.append(request)
            cause = BudgetExceeded("Original budget stop", scope=scope)
            raise DelegatedBudgetExceeded(cause, AgentTaskResult(
                task_id="stopped-child", status="failed", error=str(cause),
                diagnostics={"termination": "BudgetExceeded", "stop_reason": scope}))

        execution.implementation.method = stop
        with pytest.raises(DelegatedBudgetExceeded) as stopped:
            execution.run(proposal, context)
        assert stopped.value.scope == scope
        assert stopped.value.diagnostic["handoff"]["stop_reason"] == scope

        cached = execution.run(proposal, context)
        assert cached.disposition == "budget_exhausted"
        assert cached.attempts[-1].evidence["budget_scope"] == scope
        controller = ResearchOrchestrator(execution.services.config, tmp_path)
        with pytest.raises(BudgetExceeded) as resumed:
            controller._research_trial(store, execution.services.jobs.ledger,
                SimpleNamespace(run=lambda _: proposal), execution, context)
        assert resumed.value.scope == scope
        assert str(resumed.value) == "Original budget stop"
        assert len(calls) == 1 and not worker.implementations
        assert execution.services.jobs.ledger.snapshot()["calls"] == 0


@pytest.mark.parametrize("signal", ["shared_marker", "local_marker", "exception_scope"])
def test_cancellation_is_recorded_for_phase_and_survives_resume(tmp_path, signal):
    root = tmp_path / "task"
    phase = tmp_path / "task-prior"
    root.mkdir()
    with RunStore(phase) as store:
        execution, proposal, context = setup_case(store, SourceWorker())
        ledger = execution.services.jobs.ledger
        ledger.cancel_path = root / "cancel.requested"
        calls = []

        def stop(request):
            calls.append(request)
            if signal == "shared_marker":
                ledger.cancel_path.touch()
            elif signal == "local_marker":
                (phase / "cancel.requested").touch()
            raise BudgetExceeded("Run cancellation requested",
                scope="cancelled" if signal == "exception_scope" else "task")

        execution.implementation.method = stop
        with pytest.raises(BudgetExceeded) as stopped:
            execution.run(proposal, context)
        assert stopped.value.scope == "cancelled"
        cached = execution.run(proposal, context)
        assert cached.disposition == "cancelled"
        assert cached.attempts[-1].outcome == "cancelled"
        assert cached.attempts[-1].evidence["budget_scope"] == "cancelled"
        assert not cached.metrics and not cached.evaluated_code_version
        if signal != "local_marker":
            assert not (phase / "cancel.requested").exists()

        # A recovered result must retain its cause even after a marker is gone.
        ledger.cancel_path.unlink(missing_ok=True)
        (phase / "cancel.requested").unlink(missing_ok=True)
        controller = ResearchOrchestrator(execution.services.config, phase)
        with pytest.raises(BudgetExceeded) as resumed:
            controller._research_trial(store, ledger,
                SimpleNamespace(run=lambda _: proposal), execution, context)
        assert resumed.value.scope == "cancelled"
        assert len(calls) == 1
        assert ledger.snapshot()["calls"] == 0
