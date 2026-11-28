"""Request semantics fail inside the original model loop, with no paid calls."""

import copy
from functools import partial
import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openrse.contracts import (ExecutionSpec, KnowledgeBundle, ModelConfig, ProposalSpec,
                               ResearchContext, ScenarioSpec, ScopeSpec)
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.interfaces import plan_response, proposal_response, selection_response
from openrse.runtime.llm import JsonReasoner, schema_feedback
from test_submission_loop import Ledger, SUBMIT, native_loop, write_result_code


def candidate(identifier):
    return ProposalSpec(proposal_id=identifier, hypothesis=f"Test {identifier}", change_object="representation",
                        verification="Observe actual forward participation", expected_impact="Unmeasured")


def response_case(kind, root):
    candidates = [candidate(f"p{i}") for i in range(1, 4)]
    if kind == "count":
        return proposal_response(1, source=True), {"proposals": [p.model_dump() for p in candidates]}, {
            "proposals": [candidates[0].model_dump()]}, "too_long"
    if kind == "selection":
        return selection_response(candidates), {"proposal_id": "unknown", "rationale": "Invalid"}, {
            "proposal_id": "p1", "rationale": "Valid"}, "literal_error"
    scenario = ScenarioSpec(repository=root, source_mode="source", execution=ExecutionSpec(
        max_optimizer_steps=200, training_user_limit=2048, initialization="fresh"))
    request = PlanInput(ResearchContext(run_dir=root / "run", round_id="001", scenario=scenario),
                        candidates[0], ScopeSpec(task_id=scenario.task_id), KnowledgeBundle())
    options = {}
    if kind in {"seed", "switch", "collision"}:
        from openrse.tasks import get_adapter
        adapter = get_adapter("hstu")
        options = {"execution_capabilities": adapter.execution_capabilities(scenario),
                   "parameter_validator": partial(adapter.validate_execution_parameters, scenario)}
    response_type = plan_response(request, ["intent", "mechanism"], **options)
    good = {"implementation_task": "Implement the selected representation",
            "execution": {"max_optimizer_steps": 200, "training_user_limit": 2048, "initialization": "fresh"},
            "observations": [{"name": name, "kind": name, "question": "Does the new path participate?",
                              "criterion": "A forward intervention changes the observed output", "required": True}
                             for name in ("intent", "mechanism")]}
    bad = copy.deepcopy(good)
    if kind == "observations":
        bad["observations"][0]["kind"] = "mechanism"
        error = "missing_observations"
    elif kind == "budget":
        bad["execution"]["max_optimizer_steps"] = 201
        error = "less_than_equal"
    elif kind == "population":
        bad["execution"]["training_user_limit"] = 1024
        error = "literal_error"
    elif kind in {"seed", "switch", "collision"}:
        bad["execution"]["parameters"] = {"seed": 2024} if kind == "seed" else {"item_bias": True} if kind == "switch" else {"warmup_steps": 20, "--warmup-steps": 30}
        good["execution"].update(entrypoint="new_trainer.py", parameters={"new_bias_scale": 0.1})
        error = {"seed": "protocol_owned_execution_parameter", "switch": "unsupported_execution_parameter_type",
                 "collision": "duplicate_execution_parameter"}[kind]
    else:
        raise AssertionError(kind)
    return response_type, bad, good, error


@pytest.mark.parametrize("kind", ["count", "selection", "observations", "budget", "population", "seed", "switch", "collision"])
def test_request_semantics_are_typed_before_controller_handoff(tmp_path, kind):
    response_type, bad, good, error = response_case(kind, tmp_path)
    with pytest.raises(ValidationError) as failure:
        response_type.model_validate(bad)
    assert schema_feedback(failure.value)["schema_error_type"] == error
    assert response_type.model_validate(good)


def test_explicit_search_pool_can_exceed_final_proposal_count():
    pool = proposal_response(1, source=True, exact=False)
    assert len(pool(proposals=[candidate("p1"), candidate("p2"), candidate("p3")]).proposals) == 3
    assert "maxItems" not in pool.model_json_schema()["properties"]["proposals"]
    exact = proposal_response(1, source=True).model_json_schema()["properties"]["proposals"]
    assert exact["minItems"] == exact["maxItems"] == 1


@pytest.mark.parametrize("kind", ["count", "selection", "observations", "budget", "seed", "switch", "collision"])
def test_invalid_research_answer_is_repaired_in_same_native_agent(native_loop, kind):
    loop = native_loop
    response_type, bad, good, error = response_case(kind, loop.request.workspace)
    loop.request.role = "reasoner"
    loop.request.response_type = response_type
    loop.request.context["schema"] = response_type.model_json_schema()
    wrong = loop.helper("wrong_research", write_result_code(loop.request, {"result": bad}))
    corrected = loop.helper("fixed_research", write_result_code(loop.request, {"result": good}))
    result, model = loop.run([[wrong], [SUBMIT], [corrected], [SUBMIT]])
    assert result.status == "success", result.error
    assert result.data["result"] == good
    assert [attempt["status"] for attempt in result.diagnostics["attempts"]] == ["rejected", "accepted"]
    issue = result.diagnostics["attempts"][0]["issue"]
    assert issue["schema_error_type"] == error and issue["schema_location"]
    assert len(model.histories) == len(loop.ledger.charges) == 4
    feedback = next(message["content"] for message in model.histories[2]
                    if message["role"] == "tool" and "submission_validation" in message["content"])
    assert error in feedback and "test-handoff-secret" not in feedback


@pytest.mark.parametrize("kind", ["count", "selection", "observations", "budget", "seed", "switch", "collision"])
def test_direct_json_reasoner_repairs_the_same_request_constraints(tmp_path, monkeypatch, kind):
    response_type, bad, good, error = response_case(kind, tmp_path)
    messages = []
    answers = iter([bad, good])

    def completion(**kwargs):
        messages.append(copy.deepcopy(kwargs["messages"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(answers))))],
                               usage=SimpleNamespace(total_tokens=3))

    monkeypatch.setenv("OPENRSE_API_KEY", "test-response-secret")
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion, completion_cost=lambda **kwargs: 0.0))
    ledger = Ledger()
    result = JsonReasoner(ModelConfig(backend="litellm", model_name="openai/offline-fixture"), ledger).complete(
        "fixture_research", {"goal": "Validate the correction path"}, response_type)
    assert result.model_dump() == response_type.model_validate(good).model_dump()
    assert len(ledger.charges) == 2
    assert error in messages[1][-1]["content"] and "schema_location" in messages[1][-1]["content"]
    assert "test-response-secret" not in json.dumps(messages)


def test_schema_feedback_omits_inputs_context_and_redacts_locations():
    response_type = proposal_response(1)
    bad = {"proposals": [candidate("p1").model_dump()], "secret-field-name": "secret-input-value"}
    with pytest.raises(ValidationError) as error:
        response_type.model_validate(bad)
    feedback = schema_feedback(error.value, ("secret-field-name",))
    assert feedback == {"schema_error_type": "extra_forbidden", "schema_location": "[REDACTED]"}
    assert "secret-input-value" not in json.dumps(feedback)
