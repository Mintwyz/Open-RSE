"""Transient research failures retain evidence and can resume on the same ledger."""
import pytest
import time
from types import SimpleNamespace

from openrse.runtime.llm import ApiRequestError
from openrse.store import RunStore
from openrse.workflow import InterruptedStepError, step


def test_reasoning_transport_failure_is_bounded_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("openrse.workflow.time", SimpleNamespace(sleep=lambda _: None, monotonic=time.monotonic))
    calls = []

    def failed():
        calls.append(1)
        raise ApiRequestError({"category": "upstream_service", "http_status": 500, "hint": "Retry"})

    with RunStore(tmp_path) as store:
        with pytest.raises(ApiRequestError):
            step(store, "001", "retrieve_knowledge", failed)
        assert len(calls) == 3
        assert store.get("step:001:retrieve_knowledge")["status"] == "interrupted"
        assert step(store, "001", "retrieve_knowledge", lambda: {"facts": [1]}) == {"facts": [1]}
        assert step(store, "001", "retrieve_knowledge", failed) == {"facts": [1]}
        assert len(calls) == 3


def test_diagnosis_transport_error_survives_child_limit_and_old_failed_state(tmp_path):
    with RunStore(tmp_path) as store:
        store.set("step:001:retrieve_knowledge", {"status": "failed", "method": None,
            "agent_diagnostic": {"handoff": {"stop_reason": "task_call_limit",
                "diagnosis": {"last_provider_error": {"http_status": 500, "category": "upstream_service"}}}}})
        assert step(store, "001", "retrieve_knowledge", lambda: 7) == 7


@pytest.mark.parametrize("name", ["implement_and_check", "apply_update", "retrieve_knowledge"])
def test_ordinary_failures_do_not_replay_side_effects(tmp_path, name):
    with RunStore(tmp_path) as store:
        store.set("step:001:" + name, {"status": "failed", "method": None, "error_type": "ValueError"})
        with pytest.raises(InterruptedStepError):
            step(store, "001", name, lambda: pytest.fail("Must not rerun"))
