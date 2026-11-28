"""Regression coverage for worker handoff failures seen in the first live run."""

import json
from pathlib import Path

import pytest

from openrse.contracts import AgentTask
from openrse.runtime.context import source_snapshot
from openrse.runtime.submission import SubmissionValidationError, validate_submission


@pytest.fixture
def request_task(tmp_path):
    workspace = tmp_path / "workspace"
    output = tmp_path / "output"
    workspace.mkdir()
    output.mkdir()
    (workspace / "model.json").write_text('{"learning_rate": 0.01}', encoding="utf-8")
    (workspace / "train.py").write_text("print('train')\n", encoding="utf-8")
    return AgentTask(task_id="exp-002-analyze", role="repo_analyzer", goal="Locate edit sites",
                     workspace=workspace, output_dir=output)


def write_result(request, **changes):
    result = {"task_id": request.task_id, "summary": "Located edit sites", "data": {"files": ["model.json"]}}
    result.update(changes)
    path = request.output_dir / "result.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def check_issue(captured, field):
    issue = captured.value.issue
    assert isinstance(issue["code"], str) and issue["code"]
    assert isinstance(issue["message"], str) and issue["message"]
    assert issue["field"].startswith(field)
    return issue


def test_valid_source_and_artifact_paths_use_distinct_roots(request_task):
    request = request_task
    (request.output_dir / "checkpoint.json").write_text("{}", encoding="utf-8")
    write_result(request, data={"files": ["model.json", "train.py"], "artifacts": ["checkpoint.json"]})
    result = validate_submission(request, source_snapshot(request.workspace))
    assert result.task_id == request.task_id
    assert result.data["artifacts"] == ["checkpoint.json"]


def test_absolute_paths_are_allowed_only_within_the_correct_root(request_task):
    request = request_task
    artifact = request.output_dir / "checkpoint.json"
    artifact.write_text("{}", encoding="utf-8")
    write_result(request, data={"files": [str(request.workspace / "model.json")], "artifacts": [str(artifact)]})
    assert validate_submission(request, source_snapshot(request.workspace)).data["artifacts"] == [str(artifact)]


@pytest.mark.parametrize("path", [
    "examples/toy_recommender/model.json",  # The original round-002 analyzer submission.
    "runs/58ac3f1b85ca/rounds/001/workspace/model.json",  # The original round-001 implementer submission.
])
def test_original_project_relative_submissions_receive_actionable_rejection(request_task, path):
    request = request_task
    write_result(request, data={"files": [path]})
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    issue = check_issue(captured, "data.files")
    assert issue.get("path")
    assert Path(issue["root"]).resolve() == request.workspace.resolve()
    # Correcting the path alone is enough: the source already existed and was valid.
    write_result(request, data={"files": ["model.json"]})
    assert validate_submission(request, source_snapshot(request.workspace)).data["files"] == ["model.json"]


@pytest.mark.parametrize("kind,style", [("files", "relative"), ("files", "absolute"),
                                       ("artifacts", "relative"), ("artifacts", "absolute")])
def test_source_and_output_roots_cannot_be_crossed(request_task, kind, style):
    request = request_task
    (request.output_dir / "checkpoint.json").write_text("{}", encoding="utf-8")
    wrong_path = request.output_dir / "checkpoint.json" if kind == "files" else request.workspace / "model.json"
    value = str(wrong_path) if style == "absolute" else (
        "../output/checkpoint.json" if kind == "files" else "../workspace/model.json")
    write_result(request, data={kind: [value]})
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    check_issue(captured, f"data.{kind}")


def test_traversal_to_an_existing_outside_file_is_rejected(request_task):
    request = request_task
    (request.workspace.parent / "outside.txt").write_text("exists", encoding="utf-8")
    write_result(request, data={"files": ["../outside.txt"]})
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    check_issue(captured, "data.files")


def test_missing_artifact_is_not_fixed_by_schema_alone(request_task):
    request = request_task
    write_result(request, data={"files": ["model.json"], "artifacts": ["checkpoint.json"]})
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    check_issue(captured, "data.artifacts")
    (request.output_dir / "checkpoint.json").write_text("{}", encoding="utf-8")
    assert validate_submission(request, source_snapshot(request.workspace)).data["artifacts"] == ["checkpoint.json"]


def test_informational_references_are_not_treated_as_deliverables(request_task):
    request = request_task
    references = ["src/openrse/tasks/demo.py:14", "https://example.org/task-contract"]
    write_result(request, data={"files": ["model.json"], "references": references})
    assert validate_submission(request, source_snapshot(request.workspace)).data["references"] == references


@pytest.mark.parametrize("data", [
    {"files": "model.json"}, {"files": [7]}, {"artifacts": "checkpoint.json"},
    {"artifacts": [None]}, {"references": [False]},
])
def test_path_and_reference_lists_reject_wrong_types(request_task, data):
    request = request_task
    write_result(request, data=data)
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    check_issue(captured, "data." + next(iter(data)))


def test_missing_result_has_a_structured_error(request_task):
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request_task, source_snapshot(request_task.workspace))
    check_issue(captured, "result")


@pytest.mark.parametrize("content", ['{"secret-key": invalid}', '["secret-key"]', '{"task_id": "secret-key"}'])
def test_invalid_json_or_schema_does_not_echo_document_contents(request_task, content):
    request = request_task
    (request.output_dir / "result.json").write_text(content, encoding="utf-8")
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    assert "secret-key" not in str(captured.value) + json.dumps(captured.value.issue)


def test_wrong_task_id_does_not_echo_untrusted_id(request_task):
    request = request_task
    write_result(request, task_id="secret-key")
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    check_issue(captured, "task_id")
    assert "secret-key" not in str(captured.value) + json.dumps(captured.value.issue)


def test_tiger_extra_top_level_details_receive_specific_nonleaking_correction(request_task):
    request = request_task
    details = {"entrypoints": ["train.py"], "private_note": "secret-key"}
    write_result(request, details=details)
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    issue = check_issue(captured, "details")
    assert issue["schema_error"] == "extra_forbidden"
    assert "Move extra facts into data" in issue["message"]
    assert "secret-key" not in str(captured.value) + json.dumps(issue)
    write_result(request, data={"files": ["train.py"], "details": details})
    assert validate_submission(request, source_snapshot(request.workspace)).data["details"] == details


def test_analyzer_source_changes_remain_invalid_until_restored(request_task):
    request = request_task
    original = (request.workspace / "model.json").read_bytes()
    before = source_snapshot(request.workspace)
    write_result(request)
    (request.workspace / "model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, before)
    assert captured.value.issue["code"]
    # Rewriting result.json alone must not make a source violation valid.
    write_result(request)
    with pytest.raises(SubmissionValidationError):
        validate_submission(request, before)
    (request.workspace / "model.json").write_bytes(original)
    assert validate_submission(request, before).task_id == request.task_id


@pytest.mark.parametrize("data,code", [
    ({"interpretation": "secret-key", "evidence": ["model.json"]}, "missing_business_result"),
    ({"details": {"interpretation": "secret-key", "evidence": ["model.json"]}}, "missing_business_result"),
    ({"result": None}, "null_business_result"),
    ({"result": "secret-key"}, "invalid_business_result_type"),
    ({"result": ["secret-key"]}, "invalid_business_result_type"),
    ({"result": 42}, "invalid_business_result_type"),
    ({"result": False}, "invalid_business_result_type"),
])
def test_typed_business_wrapper_rejected_with_safe_exact_location(request_task, data, code):
    from openrse.proposal.interfaces import TaskDiagnosis

    request = request_task
    request.response_type = TaskDiagnosis
    path = write_result(request, data=data)
    original = path.read_bytes()
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    issue = check_issue(captured, "data.result")
    assert issue["code"] == code
    assert issue["schema_pointer"] == "#/properties/data/properties/result"
    assert issue["required_fields"] == ["interpretation", "evidence"]
    assert "secret-key" not in str(captured.value) + json.dumps(issue)
    # Validation must not guess, migrate or fill any business content.
    assert path.read_bytes() == original
    assert json.loads(path.read_text(encoding="utf-8"))["data"] == data


def test_typed_business_fields_still_validate_after_wrapper_is_fixed(request_task):
    from openrse.proposal.interfaces import TaskDiagnosis

    request = request_task
    request.response_type = TaskDiagnosis
    write_result(request, data={"result": {"interpretation": "secret-key"}})
    with pytest.raises(SubmissionValidationError) as captured:
        validate_submission(request, source_snapshot(request.workspace))
    issue = captured.value.issue
    assert issue["code"] == "invalid_schema"
    assert issue["schema_error_type"] == "missing"
    assert issue["schema_location"] == "evidence"
    assert issue["required_fields"] == ["interpretation", "evidence"]
    assert issue["schema_pointer"] == "#/properties/data/properties/result"
    assert "secret-key" not in json.dumps(issue)
    write_result(request, data={"result": {"interpretation": "Measured baseline", "evidence": ["model.json"]}})
    result = validate_submission(request, source_snapshot(request.workspace))
    assert TaskDiagnosis.model_validate(result.data["result"]).evidence == ["model.json"]


def test_untyped_handoff_does_not_require_business_wrapper(request_task):
    data = {"files": ["model.json"], "details": {"entrypoint": "train.py"}}
    write_result(request_task, data=data)
    assert validate_submission(request_task, source_snapshot(request_task.workspace)).data == data
