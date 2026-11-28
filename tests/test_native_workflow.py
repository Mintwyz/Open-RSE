"""Two-round native mini loop; deterministic decisions and no paid API calls."""

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openrse.config import load_config
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.agent_runner import MiniAgentRunner
from openrse.runtime.context import source_snapshot
from openrse.store import RunStore
from openrse.tasks.demo import DemoReasoner, DemoTaskAdapter


PROJECT = Path(__file__).resolve().parents[1]
STEPS = {
    "resolve_scope", "retrieve_knowledge", "generate_proposals", "select_proposal", "build_plan",
    "analyze_repository", "implement_and_check", "run_training", "evaluate", "analyze_result",
    "select_evidence", "distill_experience", "apply_update",
}


def test_two_round_native_loop_repairs_historical_paths_in_same_agent(tmp_path, monkeypatch, native_bash):
    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "1")
    mini = pytest.importorskip("minisweagent")
    if mini.__version__ != "2.4.6":
        pytest.skip("Native integration targets pinned mini-swe-agent 2.4.6")
    import minisweagent.models

    bash = native_bash
    if not bash or not Path(bash).is_file():
        pytest.skip("Actual Bash unavailable on this host")
    monkeypatch.setenv("OPENRSE_BASH", str(bash))
    monkeypatch.setenv("OPENRSE_API_KEY", "native-test-secret")
    monkeypatch.delenv("OPENRSE_API_BASE", raising=False)
    monkeypatch.setattr("openrse.orchestrator.JsonReasoner", lambda config, ledger: DemoReasoner(ledger))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion_cost=lambda **kwargs: 0.01))

    current = {}
    models, results, requests = [], [], []
    native_run = MiniAgentRunner.run

    def run_task(self, request):
        current["request"] = request
        requests.append(request)
        result = native_run(self, request)
        results.append(result)
        return result

    monkeypatch.setattr(MiniAgentRunner, "run", run_task)

    class DeterministicModel:
        def __init__(self, request):
            self.request = request
            self.abort_exceptions = []
            self.config = SimpleNamespace(model_name="deterministic", model_kwargs={"timeout": 10})
            self.calls = 0
            helper = tmp_path / f"{request.task_id}-write.py"
            helper.write_text(
                "import json,sys\nfrom pathlib import Path\n"
                f"workspace=Path({str(request.workspace)!r})\n"
                f"output=Path({str(request.output_dir)!r})\n"
                "mode=sys.argv[1]\n"
                f"changes={request.context.get('changes', {})!r}\n"
                f"is_implementer={request.role == 'implementer'!r}\n"
                "if mode=='invalid' and is_implementer:\n"
                "    model=workspace/'model.json'\n"
                "    config=json.loads(model.read_text())\n"
                "    config.update(changes)\n"
                "    model.write_text(json.dumps(config))\n"
                "    (output/'edit-count.json').write_text('1')\n"
                "files=['examples/toy_recommender/model.json'] if mode=='invalid' else ['model.json']\n"
                f"result={{'task_id':{request.task_id!r},'summary':'Deterministic native integration',"
                "'data':{'files':files,'artifacts':[]}}\n"
                "(output/'result.json').write_text(json.dumps(result),encoding='utf-8')\n",
                encoding="utf-8",
            )
            python = sys.executable.replace("\\", "/")
            self.commands = [
                "cat model.json",
                f"'{python}' '{helper.as_posix()}' invalid",
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                f"'{python}' '{helper.as_posix()}' corrected",
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]

        def _query(self, messages, **kwargs):
            if self.calls == 3:
                feedback = json.dumps(messages)
                assert "submission_validation" in feedback
                assert "missing_artifact" in feedback
                assert "data.files[0]" in feedback
            command = self.commands[self.calls]
            self.calls += 1
            return SimpleNamespace(
                message={"role": "assistant", "content": "Deterministic compatibility check",
                         "extra": {"cost": 0.01, "actions": [{"command": command}]}},
                usage=SimpleNamespace(total_tokens=2),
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
            return {"info": {"config": {"model": {"api_key": "native-test-secret"}}}}

    def get_model(*args, **kwargs):
        model = DeterministicModel(current["request"])
        models.append(model)
        return model

    monkeypatch.setattr(minisweagent.models, "get_model", get_model)
    config = load_config(PROJECT / "configs/demo.yaml")
    config.model.backend = "litellm"
    config.model.model_name = "openai/example"
    # This fixture emulates only coding-agent submissions. Its research reasoner
    # is intentionally deterministic; live research now defaults to mini_swe.
    from openrse.runtime.harnesses import REASONING
    from openrse.methods import build_registry
    def leaves(row):
        return [row] if not row["components"] else [leaf for child in row["components"] for leaf in leaves(child)]
    config.harnesses = {f"{leaf['step']}.{leaf['method_id']}": "direct_llm"
                        for row in build_registry().selected(config) for leaf in leaves(row)
                        if leaf["method_id"] in REASONING}
    config.agent_step_limit = 8
    config.budget.max_calls = 40
    # This fixture exercises the historical small-quota native submission loop.
    config.budget.min_agent_calls = 1
    config.budget.completion_reserve_ratio = 0.0
    config.budget.max_rounds = 2
    original = source_snapshot(config.scenario.repository)
    run_dir = tmp_path / "run"
    summary = ResearchOrchestrator(config, run_dir).run()

    assert len(models) == len(requests) == len(results) == 4
    assert all(model.calls == 5 for model in models)
    assert all(result.status == "success" for result in results)
    for request, result in zip(requests, results):
        attempts = result.diagnostics["attempts"]
        assert [attempt["status"] for attempt in attempts] == ["rejected", "accepted"]
        assert attempts[0]["issue"]["code"] == "missing_artifact"
        assert result.diagnostics["calls"] == 5
        assert (request.output_dir / "submission-01.json").is_file()
        assert (request.output_dir / "submission-02.json").is_file()
        assert "native-test-secret" not in result.trajectory.read_text(encoding="utf-8")
        if request.role == "implementer":
            assert (request.output_dir / "edit-count.json").read_text() == "1"
    assert source_snapshot(config.scenario.repository) == original
    assert summary["candidate_experiments"]["evaluated"] == 2
    assert summary["all_candidates_evaluated"] is True
    assert summary["champion"] == "exp-002"
    assert summary["baseline_comparison"]["improved"] is True
    assert summary["budget"]["calls"] == 30  # 20 native provider calls + 10 scripted research calls.
    assert summary["budget"]["tokens"] == 40
    assert summary["budget"]["known_cost"] == pytest.approx(0.2)
    assert summary["budget"]["unknown_cost_calls"] == 0
    assert DemoTaskAdapter().read_evaluation(run_dir / "final") == summary["metrics"]
    with RunStore(run_dir, create=False) as store:
        for round_id in ("001", "002"):
            completed = {event["details"]["step"] for event in store.events()
                         if event["kind"] == "step" and event["details"]["round_id"] == round_id
                         and event["details"]["status"] == "success"}
            assert completed == STEPS
        assert store.get("round:002:context")["memory_version"] == 1
        assert store.get("round:002:context")["memories"][0]["memory_id"] == "memory-exp-001"
        assert len(store.memories()) == 2
        assert len([event for event in store.events() if event["kind"] == "agent_submission"]) == 8
