from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from openrse.contracts import AgentTask, ModelConfig
from openrse.runtime.agent_runner import FakeAgentRunner, MiniAgentRunner, ProviderRequestError, _BudgetedModel, _validate_submission
from openrse.runtime.context import source_snapshot
from openrse.runtime.environment import HostEnvironment
from openrse.runtime.llm import FakeReasoner, JsonReasoner, ModelConfigurationError, redact


class Ledger:
    def __init__(self):
        self.charges = []

    def check(self):
        pass

    def record_call(self, cost, tokens=0):
        self.charges.append((cost, tokens))

    def remaining_seconds(self):
        return 60


class Answer(BaseModel):
    value: int


def task(tmp_path, role="implementer"):
    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "model.json").write_text('{"learning_rate": 0.01}', encoding="utf-8")
    return AgentTask(task_id="test", role=role, goal="Adjust learning rate", workspace=workspace,
                     output_dir=tmp_path / "output", context={"changes": {"learning_rate": 0.1}})


def test_fake_agent_edits_real_bytes_and_labels_trace(tmp_path):
    request = task(tmp_path)
    result = FakeAgentRunner().run(request)
    assert result.status == "success"
    assert json.loads((request.workspace / "model.json").read_text())["learning_rate"] == 0.1
    assert json.loads(result.trajectory.read_text())["backend"] == "fake"


def test_analyzer_must_not_modify_source(tmp_path):
    request = task(tmp_path, "repo_analyzer")
    before = source_snapshot(request.workspace)
    result = FakeAgentRunner().run(request)
    assert result.status == "success"
    (request.workspace / "model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        _validate_submission(request, before)


def test_missing_artifact_and_wrong_task_rejected(tmp_path):
    request = task(tmp_path)
    request.output_dir.mkdir()
    output = request.output_dir / "result.json"
    output.write_text(json.dumps({"task_id": "other", "summary": "done"}), encoding="utf-8")
    with pytest.raises(ValueError, match="task ID"):
        _validate_submission(request, {})
    output.write_text(json.dumps({"task_id": "test", "summary": "done", "data": {"files": ["missing.py"]}}))
    with pytest.raises(ValueError, match="missing artifact"):
        _validate_submission(request, {})


def test_fake_reasoner_uses_contract():
    reasoner = FakeReasoner({"answer": {"value": 7}})
    assert reasoner.complete("answer", {}, Answer).value == 7


def test_live_config_requires_key_before_request(monkeypatch):
    monkeypatch.delenv("OPENRSE_API_KEY", raising=False)
    config = ModelConfig(backend="litellm", model_name="openai/example")
    with pytest.raises(ModelConfigurationError, match="OPENRSE_API_KEY"):
        JsonReasoner(config, Ledger()).complete("answer", {}, Answer)


def test_invalid_json_correction_is_billed(monkeypatch):
    monkeypatch.setenv("OPENRSE_API_KEY", "secret")
    responses = iter(["bad JSON", '{"value": 2}'])
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=next(responses)))],
                                     usage=types.SimpleNamespace(total_tokens=11))

    mock_litellm = types.SimpleNamespace(completion=completion, completion_cost=lambda **kwargs: 0.03)
    monkeypatch.setitem(sys.modules, "litellm", mock_litellm)
    ledger = Ledger()
    result = JsonReasoner(ModelConfig(backend="litellm", model_name="openai/example"), ledger).complete("answer", {}, Answer)
    assert result.value == 2
    assert ledger.charges == [(0.03, 11), (0.03, 11)]
    assert len(calls) == 2
    assert "tools" not in calls[0]


def test_provider_error_hides_key_and_marks_unknown_cost(monkeypatch):
    monkeypatch.setenv("OPENRSE_API_KEY", "my-secret-key")

    def completion(**kwargs):
        raise RuntimeError("my-secret-key leaked from provider error")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    ledger = Ledger()
    with pytest.raises(RuntimeError) as captured:
        JsonReasoner(ModelConfig(backend="litellm", model_name="openai/example"), ledger).complete("answer", {}, Answer)
    assert "my-secret-key" not in str(captured.value)
    assert ledger.charges == [(None, 0)]


def test_redaction_covers_nested_config_and_echoed_credentials():
    assert redact({"config": {"api_key": "secret"}, "output": "secret", "items": ["https://private"]},
                  ("secret", "https://private")) == {"config": {}, "output": "[REDACTED]", "items": ["[REDACTED]"]}


def test_host_command_uses_explicit_bash_and_strips_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr("openrse.runtime.environment.resolve_bash", lambda: "bash")
    monkeypatch.setenv("OPENRSE_API_KEY", "secret")
    process = Mock(returncode=0)
    process.communicate.return_value = ("ok", None)
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", popen)
    result = HostEnvironment(tmp_path, secret_env_names=("OPENRSE_API_KEY",)).execute({"command": "pwd"})
    assert result["output"] == "ok"
    args, kwargs = popen.call_args
    assert args[0][:2] == ["bash", "-lc"]
    assert args[0][2].splitlines()[-1] == "pwd"
    assert "OPENRSE_API_KEY" not in kwargs["env"]
    assert "secret" not in str(HostEnvironment(tmp_path).get_template_vars())


def test_host_timeout_is_not_success(monkeypatch, tmp_path):
    monkeypatch.setattr("openrse.runtime.environment.resolve_bash", lambda: "bash")
    monkeypatch.setattr(subprocess, "run", Mock())
    process = Mock(returncode=-9, pid=123)
    process.communicate.side_effect = [subprocess.TimeoutExpired("bash", 1), ("partial", None)]
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr("openrse.runtime.environment.os.killpg", Mock(), raising=False)
    result = HostEnvironment(tmp_path, timeout=1).execute({"command": "sleep 99"})
    assert result["returncode"] == -1
    assert result["exception_info"] == "Command timed out."


def test_host_interrupt_kills_command_before_propagating(monkeypatch, tmp_path):
    monkeypatch.setattr("openrse.runtime.environment.resolve_bash", lambda: "bash")
    monkeypatch.setattr(subprocess, "run", Mock())
    process = Mock(pid=123)
    process.communicate.side_effect = [KeyboardInterrupt, ("", None)]
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    killpg = Mock()
    monkeypatch.setattr("openrse.runtime.environment.os.killpg", killpg, raising=False)
    with pytest.raises(KeyboardInterrupt):
        HostEnvironment(tmp_path).execute({"command": "sleep 99"})
    assert killpg.called if os.name == "posix" else process.kill.called


def test_mini_provider_failure_is_sanitized_and_billed(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "1")
    pytest.importorskip("minisweagent")

    class FailingModel:
        config = types.SimpleNamespace(model_kwargs={"timeout": 10})
        abort_exceptions = []

        def _query(self, messages, **kwargs):
            raise RuntimeError("private-api-key in provider diagnostics")

        def query(self, messages, **kwargs):
            return self._query(messages, **kwargs)

    ledger = Ledger()
    model = FailingModel()
    budgeted = _BudgetedModel(model, ledger, {"calls": 0, "cost": 0.0}, task(tmp_path), time.monotonic() + 60)
    with pytest.raises(ProviderRequestError) as captured:
        budgeted.query([])
    assert "private-api-key" not in str(captured.value)
    assert captured.value.__suppress_context__
    assert ProviderRequestError in model.abort_exceptions
    assert ledger.charges == [(None, 0)]


def test_pinned_default_agent_reads_edits_checks_and_submits(monkeypatch, tmp_path, native_bash):
    """Use the actual upstream loop with a deterministic model and actual Bash."""
    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "1")
    mini = pytest.importorskip("minisweagent")
    if mini.__version__ != "2.4.6":
        pytest.skip("Compatibility check targets pinned mini-swe-agent 2.4.6")
    import minisweagent.models

    bash = native_bash
    if not bash or not Path(bash).is_file():
        pytest.skip("Actual Bash unavailable on this host")
    monkeypatch.setenv("OPENRSE_BASH", str(bash))
    request = task(tmp_path)
    helper = tmp_path / "modify.py"
    helper.write_text(
        "import json\nfrom pathlib import Path\n"
        "p=Path('model.json')\nm=json.loads(p.read_text())\nm['learning_rate']=0.1\n"
        "p.write_text(json.dumps(m))\nassert json.loads(p.read_text())['learning_rate']==0.1\n"
        f"Path({str(request.output_dir / 'result.json')!r}).write_text(json.dumps("
        "{'task_id':'test','summary':'Changed and checked learning rate','data':{'files':['model.json']}}))\n",
        encoding="utf-8",
    )
    commands = iter(["cat model.json", f"'{sys.executable.replace(chr(92), '/')}' '{helper.as_posix()}'",
                     "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])

    class DeterministicModel:
        abort_exceptions = []
        config = types.SimpleNamespace(model_name="deterministic", model_kwargs={"timeout": 10})

        def _query(self, messages, **kwargs):
            return types.SimpleNamespace(
                message={"role": "assistant", "content": "Deterministic compatibility test",
                         "extra": {"cost": 0.01, "actions": [{"command": next(commands)}]}},
                usage=types.SimpleNamespace(total_tokens=2),
            )

        def query(self, messages, **kwargs):
            return self._query(messages, **kwargs).message

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars):
            return [{"role": "user", "content": json.dumps(outputs)}]

        def get_template_vars(self):
            return {}

        def serialize(self):
            return {"info": {"config": {"model": {"api_key": "test-secret"}}}}

    monkeypatch.setenv("OPENRSE_API_KEY", "test-secret")
    monkeypatch.setattr(minisweagent.models, "get_model", lambda *args, **kwargs: DeterministicModel())
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion_cost=lambda **kwargs: 0.01))
    ledger = Ledger()
    result = MiniAgentRunner(ModelConfig(backend="litellm", model_name="openai/example"), ledger).run(request)
    assert result.status == "success", result.error
    assert json.loads((request.workspace / "model.json").read_text())["learning_rate"] == 0.1
    assert ledger.charges == [(0.01, 2)] * 3
    assert "test-secret" not in result.trajectory.read_text()

def test_harness_overrides_require_selected_compatible_leaf(tmp_path):
    from openrse.methods import build_registry
    from openrse.contracts import AppConfig, ScenarioSpec
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    registry = build_registry()
    config.model.backend = "litellm"
    config.harnesses = {"analyze_result.hypothesis_analysis": "mini_swe"}
    selected = registry.selected(config)
    analysis = next(node for node in selected if node["step"] == "analyze_result")
    assert analysis["components"][1]["harness"]["id"] == "mini_swe"
    config.harnesses = {"evaluate.fixed_protocol": "mini_swe"}
    with pytest.raises(ValueError, match="Incompatible"):
        registry.selected(config)

def test_external_harness_binds_only_requested_atomic_leaf(tmp_path):
    from dataclasses import replace
    from openrse.methods import build_registry
    from openrse.contracts import AppConfig, ScenarioSpec, ScopeSpec, KnowledgeBundle, ResearchContext
    from openrse.methods import MethodServices
    from openrse.proposal.interfaces import GenerateInput
    from openrse.proposal.steps import GenerateProposalsStep
    from openrse.store import RunStore
    from openrse.tasks.demo import DemoReasoner
    from openrse.runtime.budget import BudgetLedger
    config = AppConfig(scenario=ScenarioSpec(repository=tmp_path))
    config.harnesses={"generate_proposals.evidence_reasoning":"local_test"}
    registry = build_registry()
    observed=[]
    with RunStore(tmp_path/"run") as store:
        def factory(services, request, method):
            observed.append((method,request.ctx.round_id))
            return replace(services,reasoner=DemoReasoner(BudgetLedger(store)))
        registry.harnesses.register("local_test","42","reason",factory)
        registry.selected(config)
        step=GenerateProposalsStep(MethodServices(config,store,None),registry)
        ctx=ResearchContext(scenario=config.scenario,round_id="001",run_dir=store.run_dir)
        batch=step.run(GenerateInput(ctx,ScopeSpec(task_id=ctx.scenario.task_id),KnowledgeBundle(),1))
        assert len(batch.proposals)==1 and observed==[("evidence_reasoning","001")]
