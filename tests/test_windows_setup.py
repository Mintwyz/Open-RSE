import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import Mock

import pytest

from openrse.contracts import ModelConfig
from openrse.runtime.environment import HostEnvironment, resolve_bash, _stop_command
from openrse.runtime.llm import provider_kwargs


def test_optional_temperature_not_sent_to_compatible_provider(monkeypatch):
    monkeypatch.setenv("OPENRSE_API_KEY", "test-only-secret")
    kwargs = provider_kwargs(ModelConfig(model_name="openai/test", temperature=None))
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == 4096


@pytest.mark.skipif(os.name != "nt", reason="Native Windows shell resolution")
def test_windows_never_implicitly_uses_wsl_launcher(monkeypatch):
    monkeypatch.delenv("OPENRSE_BASH", raising=False)
    with pytest.raises(ValueError, match="OPENRSE_BASH"):
        resolve_bash()
    monkeypatch.setenv("OPENRSE_BASH", str(Path(os.environ["SystemRoot"]) / "System32/bash.exe"))
    if Path(os.environ["OPENRSE_BASH"]).is_file():
        with pytest.raises(ValueError, match="WSL launcher"):
            resolve_bash()


def test_explicit_shell_must_exist(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRSE_BASH", str(tmp_path / "missing-bash"))
    with pytest.raises(ValueError, match="existing Bash"):
        resolve_bash()


def test_long_heredoc_reaches_native_bash_intact(native_bash, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRSE_BASH", native_bash)
    scratch = tmp_path / "launcher's 临时 directory"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    cwd = tmp_path / "agent workspace"
    cwd.mkdir()
    payload = {"summary": "推荐 $HOME ' ` " * 1024}
    document = json.dumps(payload, ensure_ascii=False)
    command = (
        "cat > result.json <<'END'\n" + document + "\nEND\n"
        'IFS= read -r message && printf "%s|%s|" "$message" "$#"\n'
        'printf done\\\n'
    )

    # Give the noninteractive tool a known inherited stdin, independent of pytest's terminal.
    stdin_file = tmp_path / "stdin"
    stdin_file.write_bytes(b"input from caller\n")
    real_popen = subprocess.Popen
    with stdin_file.open("rb") as stream:
        def launch(argv, **kwargs):
            return real_popen(argv, stdin=stream, **kwargs)

        monkeypatch.setattr(subprocess, "Popen", launch)
        result = HostEnvironment(tmp_path).execute({"command": command}, cwd=str(cwd))

    assert {key: result[key] for key in ("returncode", "output", "exception_info")} == {
        "returncode": 0, "output": "input from caller|0|done", "exception_info": ""}
    assert result["process_lifecycle"]["pid"] > 0
    assert (cwd / "result.json").read_bytes() == (document + "\n").encode("utf-8")
    assert list(scratch.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows Git Bash long-command transport")
def test_long_bash_command_cleans_up_after_timeout(native_bash, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRSE_BASH", native_bash)
    scratch = tmp_path / "transport"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    command = "#" + "a" * 12000 + "\nsleep 1"
    result = HostEnvironment(tmp_path, timeout=0.1).execute({"command": command})
    assert result["returncode"] == -1
    assert result["exception_info"] == "Command timed out."
    assert list(scratch.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows process-tree termination")
def test_windows_stop_targets_whole_command_tree(monkeypatch):
    process = Mock(pid=12345)
    run = Mock()
    monkeypatch.setattr("openrse.runtime.environment.subprocess.run", run)
    _stop_command(process)
    assert run.call_args.args[0] == ["taskkill", "/PID", "12345", "/T", "/F"]
    process.kill.assert_called_once()
