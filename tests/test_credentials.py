"""Persistent credential loading without plaintext files or console disclosure."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from openrse.runtime.credentials import credentials_path, load_credentials, save_credentials


@pytest.mark.skipif(os.name != "nt", reason="DPAPI is a Windows credential facility")
def test_encrypted_credentials_survive_a_new_process_without_echoing_key(monkeypatch, tmp_path):
    key = "unit-test-key-not-a-provider-credential"
    for name in ("OPENRSE_API_KEY", "OPENRSE_API_BASE", "OPENRSE_BASH"):
        monkeypatch.delenv(name, raising=False)
    save_credentials(key, "https://provider.example/v1")
    raw = credentials_path().read_text(encoding="utf-8")
    assert key not in raw
    assert "windows-dpapi-current-user" in raw
    code = "from openrse.runtime.credentials import load_credentials;import os,json;load_credentials();print(json.dumps({'loaded': bool(os.environ.get('OPENRSE_API_KEY')), 'base':os.environ.get('OPENRSE_API_BASE')}))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"loaded": True, "base": "https://provider.example/v1"}
    assert key not in result.stdout + result.stderr
    load_credentials()
    assert os.environ["OPENRSE_API_KEY"] == key


def test_explicit_environment_overrides_persistent_config(monkeypatch):
    record = {"version": 1, "protection": "windows-dpapi-current-user", "api_key_env": "OPENRSE_API_KEY",
              "api_base_env": "OPENRSE_API_BASE", "encrypted_key": "not-used", "api_base": "https://stored.example/v1"}
    credentials_path().write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv("OPENRSE_API_KEY", "explicit-process-key")
    monkeypatch.setenv("OPENRSE_API_BASE", "https://explicit.example/v1")
    load_credentials()
    assert os.environ["OPENRSE_API_KEY"] == "explicit-process-key"
    assert os.environ["OPENRSE_API_BASE"] == "https://explicit.example/v1"


def test_bad_credential_file_error_does_not_disclose_contents():
    secret = "must-not-be-printed-secret"
    credentials_path().write_text('{"malformed": "' + secret, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_credentials()
    assert secret not in str(error.value)
    assert "Cannot read persistent" in str(error.value)


@pytest.mark.skipif(os.name != "nt", reason="DPAPI is Windows-only")
def test_configure_command_hidden_input_saves_without_calling_api(monkeypatch, capsys):
    from openrse.cli import main
    key = "hidden-unit-test-key"
    monkeypatch.delenv("OPENRSE_API_KEY", raising=False)
    monkeypatch.setattr("openrse.cli.getpass.getpass", lambda _: key)
    assert main(["configure-api", "--api-base", "https://provider.example/v1"]) == 0
    captured = capsys.readouterr()
    assert key not in captured.out + captured.err
    assert json.loads(captured.out)["api_request_sent"] is False
    assert main(["configure-api", "--status"]) == 0
    assert json.loads(capsys.readouterr().out)["api_key_configured"] is True
