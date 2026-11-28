"""A frozen-plan precondition is a blocker, not a conditional ready decision."""
import json

import pytest
from pydantic import ValidationError

from openrse.execution.interfaces import Feasibility, RequestedFeasibility
from openrse.runtime.context import source_snapshot
from test_submission_loop import native_loop, write_result_code


@pytest.mark.parametrize("field", ["blockers", "required_plan_changes"])
def test_ready_rejects_structured_unresolved_conditions(field):
    report = {"decision": "ready", "summary": "Can run after the plan is fixed", "evidence": ["model.py"],
              "blockers": [], "required_plan_changes": []}
    report[field] = ["Frozen criterion must change"]
    with pytest.raises(ValidationError) as failure:
        RequestedFeasibility.model_validate(report)
    assert failure.value.errors(include_input=False)[0]["type"] == "ready_with_unresolved_conditions"
    # No decision is rewritten to infeasible by the validator.
    assert report["decision"] == "ready"
    report["decision"] = "infeasible"
    assert getattr(RequestedFeasibility.model_validate(report), field) == report[field]


def test_new_handoffs_require_explicit_conditions_but_historical_reports_remain_readable():
    report = {"decision": "ready", "summary": "Editable entry", "evidence": ["model.py"]}
    assert Feasibility.model_validate(report).blockers == []
    with pytest.raises(ValidationError) as failure:
        RequestedFeasibility.model_validate(report)
    assert {error["loc"] for error in failure.value.errors(include_input=False)} == {
        ("blockers",), ("required_plan_changes",)}
    current = RequestedFeasibility.model_validate({**report, "blockers": [], "required_plan_changes": []})
    assert current.decision == "ready"


def test_native_child_corrects_conditional_ready_without_changing_frozen_plan(native_loop):
    loop = native_loop
    request = loop.request
    request.response_type = RequestedFeasibility
    frozen = {"execution": {"entrypoint": "train.py", "parameters": {"optimizer": "unsupported"}}}
    request.context = {"plan": frozen}
    before = source_snapshot(request.workspace)
    report = {"decision": "ready", "summary": "Executable provided the frozen CLI option changes",
              "evidence": ["model.json"], "blockers": ["The frozen optimizer option is unsupported by the protected launcher"],
              "required_plan_changes": ["A later research round must choose a supported optimizer option"]}
    bad = loop.helper("conditional-ready", write_result_code(request, {"files": ["model.json"], "result": report}))
    fix = loop.helper("block-plan", "import json\nfrom pathlib import Path\n"
        + f"p=Path({str(request.output_dir / 'result.json')!r})\n"
        + "d=json.loads(p.read_text(encoding='utf-8'))\n"
        + "d['data']['result']['decision']='infeasible'\n"
        + "d['data']['result']['summary']='The frozen plan cannot proceed as written'\n"
        + "p.write_text(json.dumps(d),encoding='utf-8')\n")
    result, model = loop.run([[f"{bad} && openrse_submit"], [f"{fix} && openrse_submit"]], step_limit=2)
    assert result.status == "success", result.error  # Accepted analysis, not a successful experiment.
    assert result.data["result"]["decision"] == "infeasible"
    assert result.data["result"]["required_plan_changes"] == report["required_plan_changes"]
    assert [attempt["status"] for attempt in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    issue = result.diagnostics["attempts"][0]["issue"]
    assert issue["schema_error_type"] == "ready_with_unresolved_conditions"
    assert "blockers" in issue["required_fields"] and "required_plan_changes" in issue["required_fields"]
    assert len(model.histories) == len(loop.ledger.charges) == 2
    assert source_snapshot(request.workspace) == before
    assert request.context["plan"] == frozen
    original = json.loads(json.loads((request.output_dir / "submission-01.json").read_text(encoding="utf-8"))["raw"])
    assert original["data"]["result"]["decision"] == "ready"


def test_ready_can_record_research_observation_issue():
    report = RequestedFeasibility(decision="ready", summary="Dropout launch is executable",
        evidence=["train.py"], blockers=[], required_plan_changes=[],
        observation_issues={"dropout": "Repeating the same seed reproduces the same mask"})
    assert report.decision == "ready" and report.observation_issues["dropout"]
