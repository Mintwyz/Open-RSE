"""Durable nested quotas preserve formal work across agents, repairs and resume."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openrse.contracts import AppConfig
from openrse.runtime.budget import BudgetExceeded, BudgetLedger, agent_limits, call_context, child_budget
from openrse.store import RunStore
from test_source_research_methods import source_case


def test_probe_and_checker_quotas_accumulate_across_agents_attempts_and_resume(tmp_path):
    token = call_context.set({"round": "001"})
    try:
        with RunStore(tmp_path) as store:
            ledger = BudgetLedger(store, max_calls=20, max_calls_per_round=20)
            with child_budget(ledger, "screening:001", max_calls=4, reserve_calls=3):
                first = ledger.begin_provider("candidate-1-analysis")
                ledger.end_provider(first, 0.1, 2)
                with child_budget(ledger, "checker:probe-001-0:intent", max_calls=2):
                    generated = ledger.begin_provider("checker-generation")
                    ledger.end_provider(generated, None, 3)
                with child_budget(ledger, "checker:probe-001-0:intent", max_calls=2):
                    repaired = ledger.begin_provider("checker-repair-attempt-2")
                    ledger.end_provider(repaired, 0.2, 4)
                    with pytest.raises(BudgetExceeded) as stopped:
                        ledger.begin_provider("checker-repair-attempt-3")
                    assert stopped.value.scope == "sub_budget"
                    assert stopped.value.budget_key.endswith("checker:probe-001-0:intent")
                last = ledger.begin_provider("candidate-2-implementation")
            # Provider settlement belongs to the reserved scopes even after their context exits.
            ledger.end_provider(last, 0.3, 5)
        with RunStore(tmp_path) as store:
            restored = BudgetLedger(store, max_calls=20, max_calls_per_round=20)
            with child_budget(restored, "screening:001", max_calls=4, reserve_calls=3):
                with pytest.raises(BudgetExceeded) as stopped:
                    restored.begin_provider("resumed-new-agent")
                assert stopped.value.scope == "sub_budget"
            checker = store.get("budget_scope:main:001:checker:probe-001-0:intent")
            screening = store.get("budget_scope:main:001:screening:001")
            assert (checker["calls"], checker["tokens"], checker["known_cost"]) == (2, 7, 0.2)
            assert screening["calls"] == 4 and screening["tokens"] == 14
            assert screening["known_cost"] == pytest.approx(0.6)
            assert screening["unknown_cost_calls"] == 1
            restored.record_call(0, 1)  # Formal work remains possible after local quota exhaustion.
            assert restored.snapshot()["calls"] == 5
            assert store.get("budget_scope:main:001:screening:001")["calls"] == 4
    finally:
        call_context.reset(token)


def test_screening_allocation_locks_formal_reserve_against_round_remaining(tmp_path):
    token = call_context.set({"round": "001"})
    try:
        with RunStore(tmp_path) as store:
            ledger = BudgetLedger(store, max_calls=15, max_calls_per_round=12)
            for _ in range(2):
                ledger.record_call(0)
            with child_budget(ledger, "screening:001", max_calls=20, reserve_calls=4):
                assert ledger.remaining_calls() == 6
                for _ in range(6):
                    ledger.record_call(None)
                with pytest.raises(BudgetExceeded) as stopped:
                    ledger.begin_provider("overspend")
                assert stopped.value.scope == "sub_budget"
            assert ledger.remaining_calls() == 4
            for _ in range(4):
                ledger.record_call(0)
            with pytest.raises(BudgetExceeded) as stopped:
                ledger.check()
            assert stopped.value.scope == "round_calls"
            saved = store.get("budget_scope:main:001:screening:001")
            assert saved["max_calls"] == 6 and saved["reserve_calls"] == 4
    finally:
        call_context.reset(token)


def test_scoped_agent_limit_does_not_reserve_formal_work_against_checker_24(tmp_path):
    config = AppConfig(scenario={"repository": tmp_path})
    with RunStore(tmp_path / "run") as store:
        ledger = BudgetLedger(store, max_calls=1000)
        with child_budget(ledger, "checker:probe-001-0:mechanism", max_calls=24):
            limits = agent_limits(config, ledger, pending_groups=["formal", "feedback"], purpose="check")
            assert limits["step_limit"] == 24
            for _ in range(17):
                ledger.record_call(0)
            with pytest.raises(BudgetExceeded) as stopped:
                agent_limits(config, ledger, pending_groups=["formal", "feedback"], purpose="check")
            assert stopped.value.scope == "sub_budget"
        assert ledger.remaining_calls() == 983


def test_atomic_child_reservations_cannot_overspend_across_connections(tmp_path):
    with RunStore(tmp_path / "account") as store:
        BudgetLedger(store, max_calls=8)

    def attempt(index):
        with RunStore(tmp_path / "account") as account, RunStore(tmp_path / str(index)) as local:
            ledger = BudgetLedger(local, max_calls=8, budget_store=account)
            try:
                with child_budget(ledger, "screening:001", max_calls=3, reserve_calls=4):
                    ledger.begin_provider("request")
                return True
            except BudgetExceeded as stopped:
                assert stopped.scope == "sub_budget"
                return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(attempt, range(12))) == 3
    with RunStore(tmp_path / "account", create=False) as store:
        assert store.get("budget")["calls"] == 3
        assert store.get("budget_scope:main:000:screening:001")["calls"] == 3


def test_selector_hands_off_valid_probe_when_other_candidate_uses_local_allowance(source_case):
    from openrse.proposal.methods import ProbeScreeningSelector
    from test_probe_handoff import probe_request

    services, ctx, _ = source_case
    services.config.budget.probe_max_calls = 4
    services.config.budget.formal_reserve_calls = 2
    ledger = BudgetLedger(services.store, max_calls=100, max_calls_per_round=100)
    token = call_context.set({"round": ctx.round_id})
    try:
        def run(plan, context):
            # Two separate delegates per candidate spend the same screening allowance.
            ledger.record_call(None)
            ledger.record_call(None)
            if plan.proposal.proposal_id == "working":
                ledger.record_call(None)
            return ctx.champion.model_copy(update={"experiment_id": plan.experiment_id, "kind": "probe",
                "metrics": {"mse": 0.5}, "code_version": "candidate-v1"})

        shared = replace(services, runner=SimpleNamespace(ledger=ledger), run_experiment=run)
        selected = ProbeScreeningSelector(shared)(probe_request(ctx))
        assert selected.proposal_id == "broken" and selected.probe_experiment_id == "probe-001-0"
        saved = services.store.get("probe_selection:001")
        assert saved["candidates"]["probe-001-0"]["status"] == "success"
        assert saved["candidates"]["probe-001-1"]["status"] == "not_measured"
        assert ledger.snapshot()["calls"] == 4
        ledger.record_call(None)
        assert ledger.snapshot()["calls"] == 5
        assert services.store.get("budget_scope:main:001:screening:001")["calls"] == 4
    finally:
        call_context.reset(token)


@pytest.mark.parametrize("persist_failure", [False, True])
def test_exhausted_first_candidate_leaves_second_candidate_its_own_allowance(source_case, persist_failure):
    from openrse.contracts import ExecutionAttempt
    from openrse.proposal.methods import ProbeScreeningSelector
    from test_probe_handoff import probe_request

    services, ctx, _ = source_case
    services.config.budget.probe_max_calls = 4
    ledger = BudgetLedger(services.store, max_calls=1000)
    token = call_context.set({"round": ctx.round_id})
    visited = []
    try:
        def run(plan, context):
            visited.append(plan.proposal.proposal_id)
            ledger.record_call(None)
            if plan.proposal.proposal_id == "broken":
                ledger.record_call(None)
                try:
                    ledger.record_call(None)
                except BudgetExceeded as exc:
                    if not persist_failure:
                        raise
                    failed = ctx.champion.model_copy(update={"experiment_id": plan.experiment_id,
                        "kind": "probe", "status": "failed", "disposition": "budget_exhausted", "metrics": {},
                        "error": str(exc), "attempts": [ExecutionAttempt(number=1, stage="implement_and_check",
                            outcome="budget_exhausted", code_version="test", workspace=ctx.scenario.repository,
                            evidence={"budget_scope": exc.scope, "budget_key": exc.budget_key})]})
                    services.store.put_once("result:" + plan.experiment_id, failed.model_dump(mode="json"))
                    return failed
            return ctx.champion.model_copy(update={"experiment_id": plan.experiment_id, "kind": "probe",
                "metrics": {"mse": 0.5}, "code_version": "candidate-v1"})

        shared = replace(services, runner=SimpleNamespace(ledger=ledger), run_experiment=run)
        selected = ProbeScreeningSelector(shared)(probe_request(ctx))
        assert visited == ["broken", "working"]
        assert selected.proposal_id == "working" and selected.probe_experiment_id == "probe-001-1"
        assert services.store.get("budget_scope:main:001:probe-candidate:probe-001-0")["calls"] == 2
        assert services.store.get("budget_scope:main:001:probe-candidate:probe-001-1")["max_calls"] == 2
        assert services.store.get("budget_scope:main:001:probe-candidate:probe-001-1")["calls"] == 1
        saved = services.store.get("probe_selection:001")
        assert saved["candidates"]["probe-001-0"]["status"] == ("budget_exhausted" if persist_failure else "not_measured")
        if persist_failure:
            assert "result:probe-001-0" in saved["evidence"]
        ledger.record_call(None)
        assert ledger.snapshot()["calls"] == 4
    finally:
        call_context.reset(token)


def test_scope_limits_cannot_be_enlarged_on_resume(tmp_path):
    with RunStore(tmp_path) as store:
        ledger = BudgetLedger(store)
        with child_budget(ledger, "screening:001", max_calls=3, reserve_calls=4):
            ledger.record_call(0)
        with pytest.raises(ValueError, match="original allocation"):
            with child_budget(ledger, "screening:001", max_calls=4, reserve_calls=4):
                pass
