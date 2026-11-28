"""The planner and worker must resolve the same phase controls without task execution."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from openrse.contracts import ExecutionSpec, ScenarioSpec
from openrse.tasks import get_adapter
from openrse.tasks.autorse.execution import digest, resolve_execution, resolve_execution_spec


@pytest.mark.parametrize("task,mode", [(task, "retrain") for task in (
    "hstu", "rankmixer", "wukong", "intsr", "onetrans", "tiger")] + [("tiger", "fixed_checkpoint")])
@pytest.mark.parametrize("kind", ["probe", "formal"])
def test_adapter_hook_matches_persisted_request_for_each_phase(tmp_path, task, mode, kind):
    scenario = ScenarioSpec(repository=tmp_path, adapter=task, training_mode=mode, protocol_id="pinned/protocol")
    adapter = get_adapter(task)
    expected = adapter.resolve_execution_spec(scenario, kind)
    assert not list(tmp_path.iterdir()), "Resolving planner controls must not create receipt files"
    plan = SimpleNamespace(kind=kind, details=SimpleNamespace(execution=ExecutionSpec()))
    actual = resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
    assert actual["execution"] == expected
    if mode == "fixed_checkpoint":
        assert expected["initialization"] == "pretrained"
        assert "max_optimizer_steps" not in expected
        assert expected.get("max_evaluation_users") == (256 if kind == "probe" else None)
    else:
        assert expected["initialization"] == "fresh"
        assert expected.get("max_optimizer_steps") == (20 if kind == "probe" else None)


def test_resolution_is_pure_and_entrypoint_files_are_validated_only_at_receipt_boundary(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu", execution=ExecutionSpec(
        max_optimizer_steps=200, parameters={"learning-rate": .001}),
        probe_execution=ExecutionSpec(max_optimizer_steps=10))
    proposed = {"entrypoint": "not-yet-implemented.py", "parameters": {"dropout": .1}, "max_optimizer_steps": 7}
    original = deepcopy(proposed), scenario.model_dump()
    resolved = resolve_execution_spec(scenario, "probe", proposed)
    assert resolved == {"max_optimizer_steps": 7, "parameters": {"learning-rate": .001, "dropout": .1},
                        "entrypoint": "not-yet-implemented.py", "initialization": "fresh"}
    assert (proposed, scenario.model_dump()) == original
    assert not list(tmp_path.iterdir())
    plan = SimpleNamespace(kind="probe", details=SimpleNamespace(execution=ExecutionSpec(**proposed)))
    with pytest.raises(ValueError, match="existing candidate-relative file"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
    assert not (tmp_path / "artifacts").exists()


def test_formal_resolution_is_independent_of_probe_limits_and_parameters(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu",
        execution=ExecutionSpec(max_optimizer_steps=200, parameters={"learning-rate": .001}),
        probe_execution=ExecutionSpec(max_optimizer_steps=3, parameters={"learning-rate": .002}))
    assert resolve_execution_spec(scenario, "probe")["max_optimizer_steps"] == 3
    formal = resolve_execution_spec(scenario, "formal")
    assert formal["max_optimizer_steps"] == 200 and formal["parameters"] == {"learning-rate": .001}
    scenario.probe_execution = ExecutionSpec()
    scenario.execution.max_optimizer_steps = 10
    assert resolve_execution_spec(scenario, "probe")["max_optimizer_steps"] == 10


@pytest.mark.parametrize("field", ["max_optimizer_steps", "max_epochs", "max_evaluation_users",
                                  "timeout_seconds", "training_user_limit"])
def test_configured_probe_can_tighten_but_cannot_relax_the_formal_task_cap(tmp_path, field):
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu", execution=ExecutionSpec(**{field: 10}),
                            probe_execution=ExecutionSpec(**{field: 5}))
    assert resolve_execution_spec(scenario, "probe")[field] == 5
    scenario.probe_execution = ExecutionSpec(**{field: 11})
    with pytest.raises(ValueError, match=f"Probe {field} exceeds"):
        resolve_execution_spec(scenario, "probe")


def test_proposed_plan_cannot_expand_resolved_probe_budget_or_change_fixed_controls(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu", execution=ExecutionSpec(
        max_optimizer_steps=200, training_user_limit=2048, initialization="fresh"))
    with pytest.raises(ValueError, match="configured limit"):
        resolve_execution_spec(scenario, "probe", ExecutionSpec(max_optimizer_steps=21))
    with pytest.raises(ValueError, match="fixed task control"):
        resolve_execution_spec(scenario, "formal", ExecutionSpec(training_user_limit=1024))
    with pytest.raises(ValueError, match="fixed task control"):
        resolve_execution_spec(scenario, "formal", ExecutionSpec(initialization="pretrained"))
    scenario.adapter, scenario.training_mode = "tiger", "fixed_checkpoint"
    scenario.execution = ExecutionSpec()
    with pytest.raises(ValueError, match="does not train"):
        resolve_execution_spec(scenario, "probe", ExecutionSpec(max_epochs=1))
    with pytest.raises(ValueError, match="fresh initialization"):
        resolve_execution_spec(scenario, "probe", ExecutionSpec(initialization="fresh"))


@pytest.mark.parametrize("task", ["hstu", "rankmixer", "wukong", "intsr", "onetrans", "tiger"])
def test_adapter_hook_keeps_parameter_protocol_validation_without_source_inspection(tmp_path, task):
    scenario = ScenarioSpec(repository=tmp_path, adapter=task, training_mode="retrain")
    adapter = get_adapter(task)
    with pytest.raises(ValueError, match="protocol-owned"):
        adapter.resolve_execution_spec(scenario, "probe", ExecutionSpec(parameters={"seed": 2024}))
    proposed = ExecutionSpec(parameters={"new_research_parameter": .2}, entrypoint="new_train.py")
    assert adapter.resolve_execution_spec(scenario, "probe", proposed)["parameters"] == {"new_research_parameter": .2}
    assert not list(tmp_path.iterdir())


def test_valid_default_request_retains_original_byte_serialization_and_digest(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="wukong", protocol_id="protocol/full")
    plan = SimpleNamespace(kind="probe", details=SimpleNamespace(execution=ExecutionSpec()))
    expected = {"version": 1, "kind": "probe",
        "execution": {"max_optimizer_steps": 20, "initialization": "fresh", "parameters": {}},
        "protocol_id": "protocol/full", "formal_execution": {},
        "step_counting": "completed training update cycles; optimizer_step_calls recorded separately"}
    expected["sha256"] = digest(expected)
    actual = resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
    assert actual == expected
    assert (tmp_path / "artifacts/execution.json").read_text(encoding="utf-8") == json.dumps(expected, indent=2)


def test_resume_preserves_frozen_request_bytes_after_journal_key_sorting(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="rankmixer", protocol_id="fixed")
    execution = ExecutionSpec(parameters={"lr_dense": .002, "lr_decay": .75})
    plan = SimpleNamespace(kind="formal", details=SimpleNamespace(execution=execution))
    resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
    path = tmp_path / "artifacts/execution.json"
    original = path.read_bytes()
    plan.details.execution = ExecutionSpec.model_validate(json.loads(json.dumps(execution.model_dump(), sort_keys=True)))
    resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
    assert path.read_bytes() == original
    plan.details.execution.parameters["lr_dense"] = .003
    with pytest.raises(ValueError, match="frozen request"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "artifacts")
