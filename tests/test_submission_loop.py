"""Native mini loop + real Bash, with deterministic responses and no paid API."""

import copy
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openrse.contracts import AgentTask, ModelConfig
from openrse.runtime.agent_runner import MiniAgentRunner
from openrse.runtime.context import source_snapshot


class Ledger:
    def __init__(self):
        self.charges = []

    def check(self):
        pass

    def record_call(self, cost, tokens=0):
        self.charges.append((cost, tokens))

    def remaining_seconds(self):
        return 60


def assert_tool_replies_paired(messages):
    pending = set()
    for message in messages:
        if message["role"] == "assistant":
            assert not pending, "A new assistant message arrived before previous tool calls were answered"
            pending = {call["id"] for call in message.get("tool_calls", [])}
        elif message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending, "A non-tool message interrupts unanswered tool calls"
    assert not pending, "The next model request has unanswered tool calls"


@pytest.fixture
def native_loop(tmp_path, monkeypatch, native_bash):
    monkeypatch.setenv("MSWEA_SILENT_STARTUP", "1")
    mini = pytest.importorskip("minisweagent")
    if mini.__version__ != "2.4.6":
        pytest.skip("Native loop compatibility is pinned to mini-swe-agent 2.4.6")
    import minisweagent.models
    from minisweagent.models.utils.actions_toolcall import format_toolcall_observation_messages

    bash = native_bash
    if not bash or not Path(bash).is_file():
        pytest.skip("Actual Bash unavailable on this host")
    monkeypatch.setenv("OPENRSE_BASH", str(bash))
    monkeypatch.setenv("OPENRSE_API_KEY", "test-handoff-secret")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "model.json").write_text('{"learning_rate": 0.01}', encoding="utf-8")
    request = AgentTask(task_id="exp-002-analyze", role="repo_analyzer", goal="Locate the config",
                        workspace=workspace, output_dir=tmp_path / "output")
    ledger = Ledger()
    models_created = Mock()

    class ScriptedModel:
        abort_exceptions = []
        config = SimpleNamespace(model_name="deterministic", model_kwargs={"timeout": 10})

        def __init__(self, turns):
            self.turns = iter(turns)
            self.histories = []

        def _query(self, messages, **kwargs):
            assert_tool_replies_paired(messages)
            self.histories.append(copy.deepcopy(messages))
            turn = next(self.turns)
            if callable(turn):
                turn = turn(**kwargs)
            number = len(self.histories)
            actions = [{"command": command, "tool_call_id": f"call-{number}-{index}"}
                       for index, command in enumerate(turn)]
            message = {"role": "assistant", "content": f"scripted turn {number}",
                       "tool_calls": [{"id": action["tool_call_id"], "type": "function",
                                       "function": {"name": "bash", "arguments": json.dumps({"command": action["command"]})}}
                                      for action in actions],
                       "extra": {"cost": 0.01, "actions": actions}}
            return SimpleNamespace(message=message, usage=SimpleNamespace(total_tokens=2))

        def query(self, messages, **kwargs):
            return self._query(messages, **kwargs).message

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars):
            return format_toolcall_observation_messages(
                actions=message["extra"]["actions"], outputs=outputs,
                observation_template="<returncode>{{output.returncode}}</returncode>\n<output>{{output.output}}</output>\n<error>{{output.exception_info}}</error>",
                template_vars=template_vars,
            )

        def get_template_vars(self):
            return {}

        def serialize(self):
            return {"info": {"config": {"model": {"api_key": "test-handoff-secret"}}}}

    def helper(name, code):
        path = tmp_path / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        return f"'{sys.executable.replace(chr(92), '/')}' '{path.as_posix()}'"

    def run(turns, *, step_limit=30, completion=None):
        request.step_limit = step_limit
        model = ScriptedModel(turns)
        models_created.return_value = model
        monkeypatch.setattr(minisweagent.models, "get_model", models_created)
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(
            completion_cost=lambda **kwargs: 0.01, completion=completion))
        result = MiniAgentRunner(ModelConfig(backend="litellm", model_name="openai/example"), ledger).run(request)
        models_created.assert_called_once()
        return result, model

    return SimpleNamespace(request=request, ledger=ledger, helper=helper, run=run)


def _diagnostic_request(loop):
    from openrse.proposal.interfaces import diagnosis_response
    from openrse.contracts import KnowledgeSource

    source = KnowledgeSource(source="experiment:baseline:validation", sha256="a" * 64,
                             excerpt="The baseline score is 0.2.")
    loop.request.role = "reasoner"
    loop.request.response_type = diagnosis_response([source])
    from openrse.proposal.knowledge import diagnosis_handoff
    loop.request.handoff = diagnosis_handoff({"sources": [source.model_dump(mode="json")]})


def _final_reply(result, tool="submit_diagnosis"):
    message = SimpleNamespace(tool_calls=[SimpleNamespace(
        function=SimpleNamespace(name=tool, arguments=json.dumps(result)))])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=2))


def test_diagnosis_reserves_submit_turns_and_checks_evidence(native_loop):
    loop = native_loop
    _diagnostic_request(loop)
    finals = []

    def complete(**kwargs):
        assert [tool["function"]["name"] for tool in kwargs["tools"]] == ["submit_diagnosis"]
        assert "observed parent" in kwargs["messages"][1]["content"]
        finals.append(kwargs)
        evidence = "invented" if len(finals) == 1 else "experiment:baseline:validation"
        return _final_reply({"interpretation": "Check the scoring rule.", "evidence": [evidence]})

    result, model = loop.run([["printf 'observed parent'"]] * 6, completion=complete)
    assert result.status == "success" and result.data["result"]["evidence"] == ["experiment:baseline:validation"]
    assert len(model.histories) == 6 and len(finals) == 2 and len(loop.ledger.charges) == 8
    assert [attempt["status"] for attempt in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    assert result.diagnostics["reasoning_handoff"]["exploration_stop"] == "task_call_limit"
    assert result.diagnostics["reasoning_handoff"]["submission_calls"] == 2


def test_diagnosis_exploration_timeout_leaves_submit_window(native_loop, monkeypatch):
    import time
    import openrse.runtime.agent_runner as runner

    loop = native_loop
    _diagnostic_request(loop)
    clock = [time.monotonic()]
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def slow_provider(**kwargs):
        assert 0 < kwargs["timeout"] <= 30
        clock[0] += 30.01
        error = RuntimeError("test-handoff-secret")
        error.status_code = 500
        raise error

    def complete(**kwargs):
        assert kwargs["timeout"] > 0
        return _final_reply({"interpretation": "Use the measured baseline.", "evidence": ["experiment:baseline:validation"]})

    result, model = loop.run([slow_provider], completion=complete)
    assert result.status == "success"
    assert len(model.histories) == 1 and len(loop.ledger.charges) == 2
    diagnostics = result.diagnostics["reasoning_handoff"]
    assert diagnostics["exploration_stop"] == "task_time_limit"
    assert diagnostics["last_provider_error"]["http_status"] == 500
    assert "test-handoff-secret" not in result.model_dump_json()


def test_diagnosis_shell_tool_cannot_execute_during_submission(native_loop):
    loop = native_loop
    _diagnostic_request(loop)
    marker = loop.request.output_dir / "ran-shell"

    def complete(**kwargs):
        return _final_reply({"command": f"touch '{marker.as_posix()}'"}, tool="bash")

    result, model = loop.run([], step_limit=2, completion=complete)
    assert result.status == "failed" and not result.data and not marker.exists()
    assert not model.histories and len(loop.ledger.charges) == 2
    assert result.diagnostics["stop_reason"] == "submission_validation"


SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def write_result_code(request, data):
    result = {"task_id": request.task_id, "summary": "checked test-handoff-secret", "data": data}
    return ("import json\nfrom pathlib import Path\n"
            f"Path({(request.output_dir / 'result.json').as_posix()!r}).write_text(json.dumps({result!r}), encoding='utf-8')\n")


def test_invalid_path_is_corrected_in_same_native_loop_with_paired_tools(native_loop):
    loop = native_loop
    request = loop.request
    before = source_snapshot(request.workspace)
    bad = loop.helper("bad", write_result_code(request, {"files": ["examples/toy_recommender/model.json"]}))
    fix = loop.helper("fix", "import json\nfrom pathlib import Path\n"
                      f"p=Path({str(request.output_dir / 'result.json')!r})\n"
                      "data=json.loads(p.read_text(encoding='utf-8'))\ndata['data']['files']=['model.json']\n"
                      "p.write_text(json.dumps(data), encoding='utf-8')\n")
    result, model = loop.run([[bad], ["printf before-submit", SUBMIT, "printf after-submit"], [fix], [SUBMIT]])
    assert result.status == "success", result.error
    assert result.diagnostics["calls"] == 4
    assert [attempt["status"] for attempt in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    assert source_snapshot(request.workspace) == before
    # Turn 3 contains the full original history and replies to every action in turn 2.
    history = model.histories[2]
    assert sum(message["role"] == "system" for message in history) == 1
    tool_results = [message for message in history if message["role"] == "tool"]
    assert any("before-submit" in message["content"] for message in tool_results)
    assert any("after-submit" in message["content"] for message in tool_results)
    feedback = next(message["content"] for message in tool_results if "submission_validation" in message["content"])
    assert "missing_artifact" in feedback and "data.files[0]" in feedback
    assert request.workspace.as_posix() in feedback
    original = json.loads((request.output_dir / "submission-01.json").read_text(encoding="utf-8"))["raw"]
    assert "examples/toy_recommender/model.json" in original
    assert "test-handoff-secret" not in original
    assert "[REDACTED]" in original
    for path in request.output_dir.glob("*.json"):
        assert "test-handoff-secret" not in path.read_text(encoding="utf-8")
    assert len(loop.ledger.charges) == 4


def test_extra_top_level_details_are_corrected_in_same_native_loop(native_loop):
    loop = native_loop
    request = loop.request
    bad = loop.helper("bad_details", write_result_code(request, {"files": ["model.json"]})
        + f"p=Path({str(request.output_dir / 'result.json')!r})\n"
        + "result=json.loads(p.read_text(encoding='utf-8'))\nresult['details']={'entrypoint':'model.json'}\n"
        + "p.write_text(json.dumps(result),encoding='utf-8')\n")
    fix = loop.helper("fix_details", "import json\nfrom pathlib import Path\n"
        + f"p=Path({str(request.output_dir / 'result.json')!r})\n"
        + "result=json.loads(p.read_text(encoding='utf-8'))\nresult['data']['details']=result.pop('details')\n"
        + "p.write_text(json.dumps(result),encoding='utf-8')\n")
    result, model = loop.run([[bad], ["openrse_submit"], [fix], ["openrse_submit"]], step_limit=4)
    assert result.status == "success", result.error
    assert result.data["details"] == {"entrypoint": "model.json"}
    assert result.diagnostics["calls"] == 4
    assert [a["status"] for a in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    feedback = next(m["content"] for m in model.histories[2] if m["role"] == "tool"
                    and "submission_validation" in m["content"])
    assert "extra_forbidden" in feedback and "Move extra facts into data" in feedback
    assert_tool_replies_paired(model.histories[3])


def test_second_invalid_submit_stops_without_resetting_agent(native_loop):
    loop = native_loop
    bad = loop.helper("bad", write_result_code(loop.request, {"files": ["missing.py"]}))
    result, model = loop.run([[bad], [SUBMIT], [SUBMIT]])
    assert result.status == "failed"
    assert result.diagnostics["termination"] == "InvalidSubmission"
    assert result.diagnostics["stop_reason"] == "submission_validation"
    assert result.diagnostics["calls"] == 3
    assert len(result.diagnostics["attempts"]) == 2
    assert all(attempt["status"] == "rejected" for attempt in result.diagnostics["attempts"])
    assert len(model.histories) == len(loop.ledger.charges) == 3
    assert (loop.request.output_dir / "submission-01.json").is_file()
    assert (loop.request.output_dir / "submission-02.json").is_file()
    for path in loop.request.output_dir.glob("*.json"):
        assert "test-handoff-secret" not in path.read_text(encoding="utf-8")


def test_correction_uses_remaining_step_budget(native_loop):
    loop = native_loop
    bad = loop.helper("bad", write_result_code(loop.request, {"files": ["missing.py"]}))
    result, model = loop.run([[bad], [SUBMIT]], step_limit=2)
    assert result.status == "failed"
    assert result.diagnostics["termination"] == "LimitsExceeded"
    assert result.diagnostics["stop_reason"] == "task_call_limit"
    assert result.diagnostics["attempts"][0]["issue"]["code"] == "missing_artifact"
    assert result.diagnostics["calls"] == 2
    assert len(result.diagnostics["attempts"]) == 1
    assert len(model.histories) == len(loop.ledger.charges) == 2
    for path in loop.request.output_dir.glob("*.json"):
        assert "test-handoff-secret" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("steps", [1, 5])
def test_short_window_can_write_and_submit_on_its_final_call(native_loop, steps):
    loop = native_loop
    write = loop.helper("final", write_result_code(loop.request, {"files": ["model.json"]}))
    turns = [["cat model.json"] for _ in range(steps - 1)]
    result, model = loop.run([*turns, [f"{write} && openrse_submit"]], step_limit=steps)
    assert result.status == "success", result.error
    assert result.diagnostics["calls"] == len(loop.ledger.charges) == steps
    assert result.diagnostics["attempts"] == [{"attempt": 1, "status": "accepted"}]
    for index, history in enumerate(model.histories):
        prompt = history[-1]["content"]
        assert f"Remaining provider calls including this one: {steps - index}." in prompt
        assert "in the same Bash tool call" in prompt
    assert "This is your final call" in model.histories[-1][-1]["content"]


def test_legacy_heredoc_write_logs_and_submits_on_last_call(native_loop):
    loop = native_loop
    python = shlex.quote(Path(sys.executable).as_posix())
    script = write_result_code(loop.request, {"files": ["model.json"]})
    command = f"cd . && {python} - <<'PY' && {SUBMIT}\n{script}print('written 1590')\nPY"
    result, _ = loop.run([[command]], step_limit=1)
    assert result.status == "success", result.error
    assert result.diagnostics["attempts"] == [{"attempt": 1, "status": "accepted"}]


def test_printed_marker_and_failed_write_do_not_submit(native_loop):
    loop = native_loop
    write = loop.helper("final", write_result_code(loop.request, {"files": ["model.json"]}))
    marker = SUBMIT.removeprefix("echo ")
    display = f"cat <<'LOG'\n{marker}\n{SUBMIT}\nopenrse_submit\nLOG\necho '{marker}'"
    result, _ = loop.run([[write], [display], ["false && openrse_submit"], ["openrse_submit"]], step_limit=4)
    assert result.status == "success", result.error
    assert result.diagnostics["calls"] == 4
    assert result.diagnostics["attempts"] == [{"attempt": 1, "status": "accepted"}]


def test_wall_time_exit_is_distinct_from_call_limit(native_loop, monkeypatch):
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.exceptions import TimeExceeded

    def timed_out(agent):
        raise TimeExceeded({"role": "exit", "content": "TimeExceeded",
                            "extra": {"exit_status": "TimeExceeded", "submission": ""}})

    monkeypatch.setattr(DefaultAgent, "query", timed_out)
    result, _ = native_loop.run([], step_limit=5)
    assert result.diagnostics["stop_reason"] == "task_time_limit"
    assert result.diagnostics["calls"] == 0


def test_global_call_exhaustion_preserves_the_rejected_handoff(native_loop, monkeypatch):
    from openrse.runtime.budget import BudgetExceeded
    from openrse.runtime.submission import DelegatedBudgetExceeded

    loop = native_loop
    def check():
        if loop.ledger.charges:
            raise BudgetExceeded("Model call budget exhausted")

    monkeypatch.setattr(loop.ledger, "check", check)
    bad = loop.helper("bad", write_result_code(loop.request, {"files": ["missing.py"]}))
    with pytest.raises(DelegatedBudgetExceeded, match="Model call budget exhausted") as failure:
        loop.run([[f"{bad} && {SUBMIT}"]], step_limit=5)
    handoff = failure.value.diagnostic["handoff"]
    assert handoff["termination"] == "BudgetExceeded" and handoff["calls"] == 1
    assert handoff["attempts"][0]["issue"]["code"] == "missing_artifact"
    assert (loop.request.output_dir / "submission-01.json").is_file()


@pytest.mark.parametrize("failure", ["missing_artifact", "source_modified"])
def test_correction_repairs_actual_files_when_needed(native_loop, failure):
    loop = native_loop
    request = loop.request
    original = (request.workspace / "model.json").read_text(encoding="utf-8")
    data = {"files": ["model.json"], "artifacts": ["checkpoint.json"] if failure == "missing_artifact" else []}
    initial = write_result_code(request, data)
    if failure == "source_modified":
        initial += "Path('model.json').write_text('{}', encoding='utf-8')\n"
        repair = f"from pathlib import Path\nPath('model.json').write_text({original!r}, encoding='utf-8')\n"
    else:
        repair = f"from pathlib import Path\nPath({str(request.output_dir / 'checkpoint.json')!r}).write_text('{{}}', encoding='utf-8')\n"
    bad = loop.helper("initial", initial)
    fix = loop.helper("repair", repair)
    result, model = loop.run([[bad], [SUBMIT], [fix], [SUBMIT]])
    assert result.status == "success", result.error
    assert result.diagnostics["attempts"][0]["issue"]["code"] == failure
    assert result.diagnostics["calls"] == 4
    assert (request.workspace / "model.json").read_text(encoding="utf-8") == original
    if failure == "missing_artifact":
        assert (request.output_dir / "checkpoint.json").is_file()
    assert len(model.histories) == len(loop.ledger.charges) == 4

def test_reasoning_role_corrects_business_schema(native_loop):
    from openrse.contracts import Selection
    loop = native_loop
    loop.request.role = "reasoner"
    loop.request.response_type = Selection
    bad = loop.helper("bad-decision", write_result_code(loop.request, {"result":{"proposal_id":"p1"}}))
    good = loop.helper("valid-decision", write_result_code(loop.request,
        {"result":{"proposal_id":"p1","rationale":"Measured probe"}}))
    result, model = loop.run([["cat model.json"],[bad],[SUBMIT],[good],[SUBMIT]])
    assert result.status == "success"
    assert Selection.model_validate(result.data["result"]).proposal_id == "p1"
    assert result.diagnostics["attempts"][0]["status"] == "rejected"


def test_flat_diagnosis_is_corrected_in_same_child_with_real_bash(native_loop):
    from openrse.proposal.interfaces import TaskDiagnosis

    loop = native_loop
    request = loop.request
    request.role = "reasoner"
    request.response_type = TaskDiagnosis
    before = source_snapshot(request.workspace)
    # Reproduce debug2: diagnostic fields were flat in data; details was a
    # separate informational object. Repair must inspect the preserved file.
    diagnosis = {"interpretation": "Measured baseline is weak; temperature is a hypothesis",
                 "hypotheses": ["Check temperature"], "missing_evidence": [], "evidence": ["model.json"]}
    bad_data = {"files": ["model.json"], "details": {"note": "Informational only"}, **diagnosis}
    bad = loop.helper("flat-diagnosis", write_result_code(request, bad_data))
    fix = loop.helper("wrap-diagnosis", "import json\nfrom pathlib import Path\n"
        + f"p=Path({str(request.output_dir / 'result.json')!r})\n"
        + "document=json.loads(p.read_text(encoding='utf-8'))\n"
        + f"document['data']['result']={{key: document['data'].pop(key) for key in {list(diagnosis)!r}}}\n"
        + "p.write_text(json.dumps(document),encoding='utf-8')\n")
    result, model = loop.run([[f"{bad} && openrse_submit"], [f"{fix} && openrse_submit"]], step_limit=2)
    assert result.status == "success", result.error
    assert result.diagnostics["calls"] == len(model.histories) == len(loop.ledger.charges) == 2
    assert [attempt["status"] for attempt in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    issue = result.diagnostics["attempts"][0]["issue"]
    assert issue["code"] == "missing_business_result"
    assert issue["field"] == "data.result"
    assert issue["required_fields"] == ["interpretation", "evidence"]
    assert issue["schema_pointer"] == "#/properties/data/properties/result"
    assert result.data["result"] == diagnosis
    assert result.data["details"] == {"note": "Informational only"}
    assert source_snapshot(request.workspace) == before
    assert sum(message["role"] == "system" for message in model.histories[1]) == 1
    assert_tool_replies_paired(model.histories[1])
    feedback = next(message["content"] for message in model.histories[1] if message["role"] == "tool"
                    and "submission_validation" in message["content"])
    assert "not directly under data or data.details" in feedback
    assert "required_fields" in feedback and "interpretation" in feedback and "evidence" in feedback
    prompt = "\n".join(message.get("content", "") for message in model.histories[0] if message["role"] == "user")
    assert "Complete submission JSON schema" in prompt
    assert "data.result" in prompt and '"required": [' in prompt
    assert '"interpretation"' in prompt and '"evidence"' in prompt
    original = json.loads(json.loads((request.output_dir / "submission-01.json").read_text(encoding="utf-8"))["raw"])
    assert "result" not in original["data"] and original["data"]["interpretation"] == diagnosis["interpretation"]
    for path in request.output_dir.glob("*.json"):
        assert "test-handoff-secret" not in path.read_text(encoding="utf-8")


def test_repeated_flat_business_submission_still_stops_after_two_attempts(native_loop):
    from openrse.proposal.interfaces import TaskDiagnosis

    loop = native_loop
    loop.request.role = "reasoner"
    loop.request.response_type = TaskDiagnosis
    bad = loop.helper("flat-again", write_result_code(loop.request,
        {"interpretation": "Measured baseline", "evidence": ["model.json"]}))
    result, model = loop.run([[f"{bad} && openrse_submit"], ["openrse_submit"]], step_limit=3)
    assert result.status == "failed"
    assert result.diagnostics["termination"] == "InvalidSubmission"
    assert len(result.diagnostics["attempts"]) == 2
    assert all(attempt["issue"]["code"] == "missing_business_result" for attempt in result.diagnostics["attempts"])
    assert len(model.histories) == len(loop.ledger.charges) == 2


def test_method_supplies_handoff_name_tool_and_call_allocation(native_loop):
    loop = native_loop
    _diagnostic_request(loop)
    loop.request.handoff = loop.request.handoff.model_copy(update={
        "name": "hypothesis_check", "exploration_calls": 1, "submission_calls": 1,
        "tool_name": "submit_check", "instructions": "Submit the checked hypothesis using submit_check.",
    })
    def complete(**kwargs):
        assert [tool["function"]["name"] for tool in kwargs["tools"]] == ["submit_check"]
        assert kwargs["messages"][0]["content"] == loop.request.handoff.instructions
        return _final_reply({"interpretation": "Check the scoring rule.",
                             "evidence": ["experiment:baseline:validation"]}, tool="submit_check")
    result, model = loop.run([["printf 'observed parent'"]], completion=complete)
    assert result.status == "success"
    assert len(model.histories) == 1 and len(loop.ledger.charges) == 2
    assert result.diagnostics["reasoning_handoff"]["name"] == "hypothesis_check"
    assert result.diagnostics["reasoning_handoff"]["submission_calls"] == 1
