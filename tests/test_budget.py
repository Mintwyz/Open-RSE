import pytest

from openrse.runtime.budget import BudgetExceeded, BudgetLedger
from openrse.runtime.budget import agent_limits, budget_session, call_context
from openrse.store import RunStore


def test_budget_persists_across_resume_and_does_not_extend_deadline(tmp_path):
    with RunStore(tmp_path) as store:
        ledger = BudgetLedger(store, max_calls=2, wall_time_seconds=10, clock=lambda: 100)
        ledger.record_call(0.1, 7)
        ledger = BudgetLedger(store, max_calls=2, wall_time_seconds=100, clock=lambda: 105)
        assert ledger.snapshot()["calls"] == 1
        assert ledger.remaining_seconds() == 5
        ledger.record_call(None, 4)
        assert ledger.snapshot()["unknown_cost_calls"] == 1
        assert ledger.snapshot()["tokens"] == 11
        with pytest.raises(BudgetExceeded, match="call budget"):
            ledger.check()


def test_deadline_and_cost_enforcement(tmp_path):
    with RunStore(tmp_path) as store:
        ledger = BudgetLedger(store, max_cost=1, wall_time_seconds=10, clock=lambda: 100)
        assert ledger.remaining_cost() == 1
        ledger.record_call(1.2)
        assert ledger.remaining_cost() == 0
        with pytest.raises(BudgetExceeded, match="Known model cost"):
            ledger.check()
    with RunStore(tmp_path / "deadline") as store:
        ledger = BudgetLedger(store, deadline=100, clock=lambda: 100)
        before = ledger.snapshot()
        with pytest.raises(BudgetExceeded, match="wall-time"):
            ledger.check()
        assert ledger.snapshot() == before


def test_unknown_cost_is_not_reported_as_free(tmp_path):
    with RunStore(tmp_path) as store:
        ledger = BudgetLedger(store, max_cost=1)
        ledger.record_call(None)
        ledger.check()
        assert ledger.remaining_cost() is None
        assert ledger.snapshot()["unknown_cost_calls"] == 1
        with pytest.raises(ValueError):
            ledger.record_call(float("nan"))


def test_phases_share_total_and_deadline_but_not_round_allowance(tmp_path):
    with RunStore(tmp_path / "account") as account, RunStore(tmp_path / "prior") as prior, RunStore(tmp_path / "main") as main:
        a = BudgetLedger(prior, max_calls=3, max_calls_per_round=2, wall_time_seconds=20,
                         budget_store=account, phase="prior", clock=lambda: 100)
        token = call_context.set({"round": "001", "kind": "probe"})
        try:
            first = a.begin_provider("probe")
            a.end_provider(first, None, 7, "provider_error")
            a.begin_provider("repair")
            with pytest.raises(BudgetExceeded) as failure:
                a.begin_provider("another-subagent")
            assert failure.value.scope == "round_calls"
            b = BudgetLedger(main, max_calls=3, max_calls_per_round=2, wall_time_seconds=1000,
                             budget_store=account, phase="main", clock=lambda: 105)
            assert b.remaining_calls() == 1 and b.remaining_seconds() == 15
            last = b.begin_provider("formal")
            b.end_provider(last, 0.2, 9)
            with pytest.raises(BudgetExceeded) as failure:
                b.begin_provider("extra")
            assert failure.value.scope == "task_calls"
            assert account.get("budget")["calls"] == 3
            assert account.get("budget")["tokens"] == 16
            assert prior.get("budget")["calls"] == 2
            assert main.get("budget")["calls"] == 1
        finally:
            call_context.reset(token)


def test_atomic_reservations_cannot_overspend_across_connections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with RunStore(tmp_path / "account") as store:
        BudgetLedger(store, max_calls=5)

    def attempt(index):
        with RunStore(tmp_path / "account") as account, RunStore(tmp_path / str(index)) as local:
            ledger = BudgetLedger(local, max_calls=5, budget_store=account, phase=str(index))
            try:
                ledger.begin_provider("request")
                return True
            except BudgetExceeded:
                return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(attempt, range(12))) == 5
    with RunStore(tmp_path / "account", create=False) as store:
        assert store.get("budget")["calls"] == 5
        assert store.get("budget")["unknown_cost_calls"] == 5


def test_resume_does_not_refund_unknown_or_reset_round_and_rebuilds_projection(tmp_path):
    with RunStore(tmp_path / "account") as account, RunStore(tmp_path / "phase") as local:
        ledger = BudgetLedger(local, max_calls=9, max_calls_per_round=1, budget_store=account)
        token = call_context.set({"round": "001"})
        try:
            key = ledger.begin_provider("lost-response")
            local.set("budget", {"calls": 0})  # Simulate a crash before the local projection persisted.
            restored = BudgetLedger(local, max_calls=9, max_calls_per_round=1, budget_store=account)
            assert local.get("budget")["calls"] == 1
            assert local.get("call:" + key)["status"] == "unknown"
            with pytest.raises(BudgetExceeded, match="round"):
                restored.check()
        finally:
            call_context.reset(token)
        with pytest.raises(ValueError, match="authorization"):
            BudgetLedger(local, max_calls=10, max_calls_per_round=1, budget_store=account)


def test_effective_agent_limits_and_historical_defaults(tmp_path):
    from openrse.config import archived_config
    from openrse.contracts import AppConfig
    raw = {"scenario": {"repository": str(tmp_path)}}
    current = AppConfig.model_validate(raw)
    assert (current.budget.max_calls, current.budget.max_calls_per_round) == (2000, 1000)
    assert (current.agent_step_limit, current.agent_timeout) == (80, 1200)
    old = archived_config(raw)
    assert (old.budget.max_calls, old.budget.max_calls_per_round, old.budget.wall_time_seconds) == (150, None, 600)
    assert (old.agent_step_limit, old.agent_timeout) == (30, 180)
    assert current.probe_selection == old.probe_selection == "hypothesis"
    source_raw = {"scenario": {"repository": str(tmp_path), "source_mode": "source"}}
    assert AppConfig.model_validate(source_raw).probe_selection == "implementation"
    assert archived_config(source_raw).probe_selection == "hypothesis"
    with RunStore(tmp_path / "run") as store:
        ledger = BudgetLedger(store, max_calls=1000, wall_time_seconds=7200, clock=lambda: 100)
        assert agent_limits(current, ledger) == {"step_limit": 80, "timeout_seconds": 1200}


def test_shared_cancellation_and_missing_binding_fail_closed(tmp_path):
    import json
    from openrse.contracts import BudgetConfig
    root = tmp_path / "named"
    phase = tmp_path / "named-prior"
    phase.mkdir()
    (phase / ".acceptance-owner").write_text(str(root.resolve()))
    config = BudgetConfig()
    with RunStore(root / "budget") as account:
        account.set("budget_owner", str(root.resolve()))
        BudgetLedger(account, max_cost=config.max_cost)
    with RunStore(phase) as local:
        with pytest.raises(ValueError, match="binding is missing"):
            with budget_session(local, config):
                pass
        (phase / "budget.binding.json").write_text(json.dumps({"root": str(root.resolve()), "phase": "prior"}))
        with budget_session(local, config) as ledger:
            (root / "cancel.requested").touch()
            with pytest.raises(BudgetExceeded) as error:
                ledger.begin_provider("cancelled")
            assert error.value.scope == "cancelled"
            assert ledger.snapshot()["calls"] == 0
