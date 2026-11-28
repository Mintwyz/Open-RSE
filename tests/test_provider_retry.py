"""Transient transport retries preserve the same request and charge each attempt."""
import sys
import time
from types import SimpleNamespace

import pytest

from openrse.contracts import ModelConfig
from openrse.runtime.agent_runner import ProviderRequestError, _BudgetedModel
from openrse.runtime.budget import BudgetExceeded
from openrse.runtime.llm import JsonReasoner
from test_runtime import Answer, Ledger, task


class ProviderError(RuntimeError):
    def __init__(self, status):
        self.status_code = status
        super().__init__("private-provider-secret")


@pytest.fixture(autouse=True)
def no_real_wait(monkeypatch):
    monkeypatch.setattr("openrse.runtime.llm.time.sleep", lambda _: None)


def response():
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":2}'))],
                           usage=SimpleNamespace(total_tokens=7))


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_direct_provider_recovers_same_request_and_bills_failed_call(monkeypatch, status):
    monkeypatch.setenv("OPENRSE_API_KEY", "private-provider-secret")
    calls = []
    def completion(**kwargs):
        calls.append(kwargs)
        assert kwargs["max_retries"] == 0
        if len(calls) == 1:
            raise ProviderError(status)
        return response()
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion, completion_cost=lambda **_: 0.02))
    ledger = Ledger()
    value = JsonReasoner(ModelConfig(backend="litellm", model_name="openai/test"), ledger).complete("x", {}, Answer)
    assert value.value == 2 and len(calls) == 2
    assert calls[0]["messages"] == calls[1]["messages"]
    assert ledger.charges == [(None, 0), (0.02, 7)]


@pytest.mark.parametrize("status,expected", [(500, 3), (401, 1), (404, 1), (429, 1)])
def test_direct_retry_is_bounded_and_does_not_retry_configuration_errors(monkeypatch, status, expected):
    monkeypatch.setenv("OPENRSE_API_KEY", "private-provider-secret")
    def completion(**kwargs):
        raise ProviderError(status)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    ledger = Ledger()
    with pytest.raises(RuntimeError) as error:
        JsonReasoner(ModelConfig(backend="litellm", model_name="openai/test"), ledger).complete("x", {}, Answer)
    assert "private-provider-secret" not in str(error.value)
    assert ledger.charges == [(None, 0)] * expected


@pytest.mark.parametrize("limit,recovers", [(3, True), (2, False)])
def test_mini_provider_retry_respects_child_call_limit(tmp_path, monkeypatch, limit, recovers):
    pytest.importorskip("minisweagent")
    from minisweagent.exceptions import LimitsExceeded
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion_cost=lambda **_: 0.02))
    class Model:
        abort_exceptions = []
        config = SimpleNamespace(model_name="test", model_kwargs={"timeout": 10})
        calls = 0
        def _query(self, messages, **kwargs):
            self.calls += 1
            if self.calls <= 2:
                raise ProviderError(500)
            return response()
        def query(self, messages, **kwargs):
            return self._query(messages, **kwargs)
    ledger, model, state = Ledger(), Model(), {"calls": 0, "cost": 0.0}
    request = task(tmp_path).model_copy(update={"step_limit": limit})
    wrapped = _BudgetedModel(model, ledger, state, request, time.monotonic() + 60)
    if recovers:
        assert wrapped.query([]).choices[0].message.content == '{"value":2}'
        assert ledger.charges == [(None, 0), (None, 0), (0.02, 7)]
    else:
        with pytest.raises(LimitsExceeded):
            wrapped.query([])
        assert ledger.charges == [(None, 0)] * 2
    assert model.calls == state["calls"] == limit
    assert ProviderRequestError in model.abort_exceptions


def test_shared_budget_stops_direct_retry_before_a_new_request(monkeypatch):
    monkeypatch.setenv("OPENRSE_API_KEY", "private-provider-secret")
    class Limited(Ledger):
        def check(self):
            if self.charges:
                raise BudgetExceeded("Round calls exhausted", scope="round_calls")
    def completion(**kwargs):
        raise ProviderError(500)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    ledger = Limited()
    with pytest.raises(BudgetExceeded) as error:
        JsonReasoner(ModelConfig(backend="litellm", model_name="openai/test"), ledger).complete("x", {}, Answer)
    assert error.value.scope == "round_calls"
    assert ledger.charges == [(None, 0)]
