"""Configuration must stay portable and must not persist resolved credentials."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from openrse.config import check_model, load_config, save_config
from openrse.contracts import AppConfig, ArtifactBundle, ExperimentResult, ModelConfig, ScenarioSpec


def test_relative_paths_resolve_from_config_and_survive_roundtrip(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_file = config_dir / "task.yaml"
    config_file.write_text(
        "scenario:\n"
        "  repository: ../task\n"
        "  python: ../env/bin/python\n"
        "  knowledge_paths: [../knowledge/paper.md]\n"
        "run_root: ../runs\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    config = load_config(config_file)
    assert config.scenario.repository == (tmp_path / "task").resolve()
    assert config.scenario.python == str((tmp_path / "env/bin/python").resolve())
    assert config.scenario.knowledge_paths == [(tmp_path / "knowledge/paper.md").resolve()]
    assert config.run_root == (tmp_path / "runs").resolve()

    resolved = elsewhere / "resolved.yaml"
    save_config(config, resolved)
    assert load_config(resolved) == config


def test_missing_key_names_the_variable_and_never_the_secret(tmp_path, monkeypatch):
    config = AppConfig(
        scenario=ScenarioSpec(repository=tmp_path),
        model=ModelConfig(backend="litellm", model_name="openai/test-model", api_key_env="TEST_RSE_KEY"),
    )
    monkeypatch.delenv("TEST_RSE_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_RSE_KEY"):
        check_model(config)

    secret = "a-private-key-that-must-not-be-persisted"
    monkeypatch.setenv("TEST_RSE_KEY", secret)
    monkeypatch.setenv("OPENRSE_API_BASE", "https://provider.example/v1")
    check_model(config)
    saved = tmp_path / "resolved.yaml"
    save_config(config, saved)
    serialized = saved.read_text(encoding="utf-8")
    assert secret not in serialized
    assert "https://provider.example/v1" not in serialized
    assert "TEST_RSE_KEY" in serialized


def test_inline_credential_configuration_is_rejected(tmp_path):
    # Secret values belong in the environment; misspelled knobs must not be silently ignored.
    config_file = tmp_path / "unsafe.yaml"
    config_file.write_text(
        "scenario:\n  repository: .\nmodel:\n  api_key: inline-value\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError) as error:
        load_config(config_file)
    assert error.value.errors()[0]["loc"] == ("model", "api_key")


def test_cli_validation_error_does_not_echo_inline_credential(tmp_path, capsys):
    from openrse.cli import main

    secret = "private-inline-key-must-not-appear-in-cli-output"
    config_file = tmp_path / "unsafe.yaml"
    config_file.write_text(
        f"scenario:\n  repository: .\nmodel:\n  api_key: {secret}\n", encoding="utf-8"
    )
    assert main(["doctor", "--config", str(config_file)]) == 1
    output = capsys.readouterr()
    assert "model.api_key" in output.err
    assert secret not in output.out + output.err


@pytest.mark.parametrize("metric", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_evaluation_cannot_enter_persisted_contract(tmp_path, metric):
    with pytest.raises(ValidationError):
        ExperimentResult(
            experiment_id="exp-1", round_id="1", kind="formal", status="success",
            protocol_id="validation-v1", checks_passed=True, metrics={"mse": metric},
            artifacts=ArtifactBundle(workspace=tmp_path),
        )


def test_fake_configuration_loads_when_live_provider_imports_are_unavailable(tmp_path):
    config_file = tmp_path / "offline.yaml"
    config_file.write_text("scenario:\n  repository: .\nmodel:\n  backend: fake\n", encoding="utf-8")
    # Run a fresh interpreter to ensure optional packages were not already cached by pytest.
    script = """
import builtins, json, sys
from pathlib import Path
original_import = builtins.__import__
def deny_provider_imports(name, *args, **kwargs):
    if name.split('.')[0] in {'litellm', 'minisweagent', 'openai'}:
        raise ImportError('Optional provider intentionally unavailable')
    return original_import(name, *args, **kwargs)
builtins.__import__ = deny_provider_imports
from openrse.config import load_config, check_model
config = load_config(Path(sys.argv[1]))
check_model(config)
print(json.dumps({'backend': config.model.backend}))
"""
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root / "src")
    completed = subprocess.run(
        [sys.executable, "-c", script, str(config_file)], env=env,
        capture_output=True, text=True, check=True,
    )
    assert json.loads(completed.stdout) == {"backend": "fake"}


def test_one_task_yaml_preserves_budget_and_harness_without_recipe_wrapper(tmp_path):
    config_file = tmp_path / "task.yaml"
    config_file.write_text(
        "scenario: {repository: ., adapter: demo}\n"
        "budget: {max_calls: 17}\n"
        "methods: {resolve_scope: constrained}\n"
        "harnesses: {generate_proposals.evidence_reasoning: direct_llm}\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.budget.max_calls == 17 and config.methods.resolve_scope == "constrained"
    assert config.harnesses == {"generate_proposals.evidence_reasoning": "direct_llm"}
    config_file.write_text("recipe: {base: task.yaml}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="use a task YAML"):
        load_config(config_file)
