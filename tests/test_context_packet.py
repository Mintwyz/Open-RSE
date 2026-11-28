"""The visible submission schema must match the gate, including nested business output."""

import copy
import json

from openrse.contracts import ProposalBatch
from openrse.runtime.context import context_packet


def test_typed_prompt_wraps_business_schema_and_preserves_its_references(tmp_path):
    business = ProposalBatch.model_json_schema()
    original = copy.deepcopy(business)
    context = {"schema": business, "role": "reasoner", "task_python": "task-python"}
    prompt = context_packet("Generate proposals", context, tmp_path / "result.json", "round-001",
                            tmp_path, response_schema=business)
    raw = prompt.split("Complete submission JSON schema:\n", 1)[1].split("\nWrite your result", 1)[0]
    schema = json.loads(raw)
    data = schema["properties"]["data"]
    assert data["required"] == ["result"]
    assert data["properties"]["result"]["required"] == ["proposals"]
    assert schema["properties"]["task_id"]["const"] == "round-001"

    def check_references(value):
        if isinstance(value, dict):
            if "$ref" in value:
                target = schema
                for part in value["$ref"].removeprefix("#/").split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
                assert target
            for item in value.values():
                check_references(item)
        elif isinstance(value, list):
            for item in value:
                check_references(item)

    check_references(schema)
    shape = json.JSONDecoder().raw_decode(prompt.split("Required JSON shape: ", 1)[1])[0]
    assert shape["data"]["result"] == {}
    assert "empty object is only a placeholder" in prompt
    assert "Do not flatten business fields into data or data.details" in prompt
    assert "task-python" in prompt
    assert business == original and context["schema"] == original
    assert prompt.count('"title": "ProposalBatch"') == 1


def test_untyped_coding_task_keeps_generic_submission_contract(tmp_path):
    prompt = context_packet("Modify source", {}, tmp_path / "result.json", "code-001", tmp_path)
    shape = json.JSONDecoder().raw_decode(prompt.split("Required JSON shape: ", 1)[1])[0]
    assert "result" not in shape["data"]
    assert "Complete submission JSON schema" not in prompt
    assert "data.details" in prompt
