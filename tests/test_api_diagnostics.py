import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openrse.cli import main
from openrse.contracts import ModelConfig
from openrse.runtime.llm import ApiRequestError, classify_api_error
from openrse.runtime.llm import check_api
from openrse.runtime.llm import _probe_error_details
from openrse.store import RunStore
from openrse.workflow import step


@pytest.mark.parametrize("status,category", [
    (400, "bad_request"), (401, "authentication"), (402, "quota"),
    (403, "permission"), (404, "route_or_model_not_found"),
    (429, "rate_limit_or_quota"), (500, "upstream_service"), (504, "timeout"),
])
def test_http_diagnostics_do_not_expose_provider_text(status, category):
    exc = RuntimeError("temperature rejected; secret-key https://private.example")
    exc.status_code = status
    error = classify_api_error(exc)
    assert error.diagnostic["category"] == category
    assert error.diagnostic["http_status"] == status
    assert error.diagnostic["mentioned_parameters"] == ["temperature"]
    output = str(error) + json.dumps(error.diagnostic)
    assert "secret-key" not in output
    assert "private.example" not in output


def test_failed_step_persists_only_safe_diagnostic(tmp_path):
    def fail():
        raise classify_api_error(RuntimeError("secret-key")) from None

    with RunStore(tmp_path / "run") as store:
        with pytest.raises(ApiRequestError):
            step(store, "001", "generate_proposals", fail)
        saved = store.get("step:001:generate_proposals")
        assert saved["status"] == "failed"
        assert saved["api_diagnostic"]["category"] == "provider_error"
        assert "secret-key" not in json.dumps([saved, store.events()])


@pytest.mark.parametrize("content,valid", [('{"ok": true}', True), ('{"ok": 1}', False), ("secret-key", False), (None, False)])
def test_probe_one_request_no_retries_no_raw_output(monkeypatch, content, valid):
    monkeypatch.setenv("OPENRSE_API_KEY", "secret-key")
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(total_tokens=9))
    completion = Mock(return_value=response)
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    result = check_api(ModelConfig(backend="litellm", model_name="openai/example", temperature=None))
    assert result["json_ok"] is valid
    assert result["total_tokens"] == 9
    assert result["tools_verified"] is False
    assert "secret-key" not in json.dumps(result)
    completion.assert_called_once()
    assert completion.call_args.kwargs["num_retries"] == 0
    assert "temperature" not in completion.call_args.kwargs


def test_cli_probe_error_safe_and_does_not_create_run(tmp_path, monkeypatch, capsys):
    config = tmp_path / "live.yaml"
    config.write_text("run_root: runs\nscenario:\n  repository: .\nmodel:\n  backend: litellm\n  model_name: openai/example\n", encoding="utf-8")
    monkeypatch.setenv("OPENRSE_API_KEY", "secret-key")
    exc = RuntimeError("secret-key https://private.example")
    exc.status_code = 401
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=Mock(side_effect=exc)))
    assert main(["check-api", "--config", str(config)]) == 1
    output = capsys.readouterr()
    assert "authentication" in output.err
    assert "401" in output.err
    assert "secret-key" not in output.err + output.out
    assert not (tmp_path / "runs").exists()


def test_probe_routes_and_selected_error_fields_are_redacted():
    exc = RuntimeError("This raw exception must not appear")
    exc.body = {"error": {"message": "Unknown model; key secret-key; Bearer another-token; https://host/?token=other",
                          "code": "model_not_found", "type": "invalid_request_error",
                          "headers": {"Authorization": "hidden-header"}}, "request": "hidden-prompt"}
    exc.response = SimpleNamespace(request=SimpleNamespace(url="https://user:password@host/v1/chat/completions?key=secret-key"))
    details = _probe_error_details(exc, {"api_key": "secret-key", "api_base": "https://user:password@host/v1?key=secret-key"}, "openai/example")
    assert details["configured_api_base"] == "https://host/v1"
    assert details["exception_request_url"] == "https://host/v1/chat/completions"
    assert details["provider_error"]["code"] == "model_not_found"
    output = json.dumps(details)
    for secret in ("secret-key", "another-token", "password", "hidden-header", "hidden-prompt", "raw exception", "token=other"):
        assert secret not in output


def test_probe_extracts_response_json_and_handles_non_json():
    exc = RuntimeError("private raw error")
    exc.response = SimpleNamespace(json=lambda: {"error": {"message": "Invalid URL (POST /v1/chat/completions)"}})
    kwargs = {"api_key": "secret"}
    details = _probe_error_details(exc, kwargs, "openai/example")
    assert details["api_base_configured"] is False
    assert details["provider_error"]["message"].startswith("Invalid URL")
    exc.response.json = Mock(side_effect=ValueError("html body"))
    assert _probe_error_details(exc, kwargs, "openai/example")["provider_error"] == {}
