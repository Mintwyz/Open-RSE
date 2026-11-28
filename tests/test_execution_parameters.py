"""Planning allows new source CLI names; the implemented launcher must consume them."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openrse.contracts import ExecutionSpec, ScenarioSpec
from openrse.execution.interfaces import CandidateFailure
from openrse.tasks import get_adapter
from openrse.tasks.autorse.execution_support import parameter_contract, validate_parameters, launch_arguments
from openrse.runtime.workspace import source_digest


def test_new_entrypoint_and_imported_cli_are_allowed_then_validated(tmp_path, monkeypatch):
    contract = parameter_contract("hstu")
    validate_parameters({"new_bias_scale": 0.1}, contract)  # Not yet implemented.
    (tmp_path / "train.py").write_text("import argparse\np=argparse.ArgumentParser()\n")
    (tmp_path / "new_trainer.py").write_text("from options import parser\n")
    (tmp_path / "options.py").write_text("import argparse\nparser=argparse.ArgumentParser()\nparser.add_argument('--new-bias-scale', type=float)\n")
    with pytest.raises(ValueError, match="no declared CLI"):
        validate_parameters({"new_bias_scale": 0.1}, contract, tmp_path, "train.py")
    assert validate_parameters({"new_bias_scale": 0.1}, contract, tmp_path, "new_trainer.py") == {"new_bias_scale": "--new-bias-scale"}
    before = source_digest(tmp_path)
    monkeypatch.setenv("OPENRSE_EXECUTION", json.dumps({"execution": {
        "entrypoint": "new_trainer.py", "parameters": {"new_bias_scale": 0.1}}}))
    monkeypatch.setenv("OPENRSE_EXECUTION_TASK", "hstu")
    monkeypatch.setenv("OPENRSE_CANDIDATE_ROOT", str(tmp_path))
    script, args = launch_arguments(tmp_path / "train.py", ["--seed", 2024])
    assert script == tmp_path / "new_trainer.py"
    assert args == ["--seed", "2024", "--new-bias-scale", "0.1"]
    assert source_digest(tmp_path) == before  # Existing prepared source is never rewritten.


def test_unknown_implemented_parameter_fails_before_job_submission(tmp_path, monkeypatch):
    (tmp_path / "model.json").write_text('{"num_blocks":4}')
    (tmp_path / "train.py").write_text("import argparse\np=argparse.ArgumentParser()\n")
    scenario = ScenarioSpec(repository=tmp_path, adapter="hstu", source_mode="source")
    adapter = get_adapter("hstu")
    adapter.scenario = scenario
    plan = SimpleNamespace(kind="formal", details=SimpleNamespace(execution=ExecutionSpec(parameters={"new_bias_scale": .1})))
    monkeypatch.setattr(adapter, "command", lambda *a: pytest.fail("Unimplemented CLI reached job creation"))
    with pytest.raises(CandidateFailure, match="preflight failed"):
        adapter.training_command(scenario, plan, tmp_path, tmp_path / "out")


def test_rankmixer_config_rules_match_worker_without_restricting_new_settings(tmp_path):
    contract = parameter_contract("rankmixer")
    validate_parameters({"new_feature": True}, contract)
    (tmp_path / "config.yaml").write_text("new_feature: false\n")
    validate_parameters({"new_feature": True}, contract, tmp_path)
    with pytest.raises(ValueError, match="protocol-owned"):
        validate_parameters({"seed": 2024}, contract, tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        validate_parameters({"missing_feature": True}, contract, tmp_path)


@pytest.mark.parametrize("task", ["hstu", "tiger", "rankmixer", "wukong", "intsr", "onetrans"])
def test_task_capabilities_publish_the_same_parameter_rules_used_by_runtime(tmp_path, task):
    adapter = get_adapter(task)
    scenario = ScenarioSpec(repository=tmp_path, adapter=task, source_mode="source", training_mode="retrain")
    assert adapter.execution_capabilities(scenario)["parameters"] == parameter_contract(task)
    with pytest.raises(ValueError, match="protocol-owned"):
        adapter.validate_execution_parameters(scenario, {"seed": 2024})


def test_research_identity_excludes_trial_budgets_and_normalizes_initialization():
    from openrse.runtime.research_context import research_execution

    assert research_execution(ExecutionSpec()) == research_execution(
        ExecutionSpec(initialization="fresh", max_epochs=1, timeout_seconds=10))
    assert research_execution(ExecutionSpec(parameters={"dropout": .1})) != research_execution(ExecutionSpec())


def test_parameter_comparison_uses_parent_overrides_and_literal_launcher_defaults(tmp_path):
    from openrse.runtime.research_context import execution_evidence

    (tmp_path / "train.py").write_text("import argparse\np=argparse.ArgumentParser()\np.add_argument('--dropout', default=0.0)\n")
    scenario = ScenarioSpec(repository=tmp_path, adapter="wukong", source_mode="source")
    shared = SimpleNamespace(adapter=get_adapter("wukong"), store=SimpleNamespace(get=lambda key: None))
    context = SimpleNamespace(scenario=scenario, champion=None)
    plan = SimpleNamespace(details=SimpleNamespace(execution=ExecutionSpec(parameters={"dropout": .0}, entrypoint="train.py")))
    assert not execution_evidence(shared, context, plan)["changed"]
    plan.details.execution.parameters["dropout"] = .1
    assert execution_evidence(shared, context, plan)["changed"]
    scenario.execution = ExecutionSpec(parameters={"dropout": .1})
    assert not execution_evidence(shared, context, plan)["changed"]
    plan.details.execution.parameters = {"--dropout": .2}
    assert execution_evidence(shared, context, plan)["changed"]


@pytest.mark.parametrize("argv", [None, ["train.py"], ["train.py", "--dropout", "0.0"]])
def test_receipt_rejects_omitted_or_ignored_execution_parameter(argv):
    from openrse.tasks.autorse.execution import validate_execution_receipt

    request = {"sha256": "frozen", "execution": {"parameters": {"dropout": .1}}}
    observed = {"request_sha256": "frozen", "optimizer_steps": 1, "initialization": "fresh"}
    with pytest.raises(ValueError, match="candidate command|did not consume"):
        validate_execution_receipt(request, observed, task="wukong", candidate_argv=argv)
    validate_execution_receipt(request, observed, task="wukong", candidate_argv=["train.py", "--dropout", "0.10"])


def test_parameter_only_source_experiment_is_measured_and_cached(tmp_path):
    import shutil
    from dataclasses import replace
    from openrse.contracts import AgentTaskResult, ResearchContext
    from openrse.execution import ExecutionModule
    from openrse.execution.methods import register_methods
    from openrse.methods import MethodRegistry
    from openrse.store import RunStore
    from openrse.tasks.demo import DemoTaskAdapter
    from test_execution_methods import PROJECT, load_config, plan, services

    source = tmp_path / "source"
    shutil.copytree(PROJECT / "examples/toy_recommender", source)
    trainer = source / "train.py"
    trainer.write_text(trainer.read_text().replace('args = parser.parse_args()',
        'parser.add_argument("--learning-rate", type=float)\nargs = parser.parse_args()').replace(
        'weight, bias = 0.0, 0.0',
        'if args.learning_rate is not None: config["learning_rate"] = args.learning_rate\nweight, bias = 0.0, 0.0'))
    config = load_config(PROJECT / "configs/demo.yaml")
    config.scenario.repository, config.scenario.source_mode = source, "source"

    class ParameterAdapter(DemoTaskAdapter):
        def training_command(self, scenario, candidate, workspace, artifacts):
            command = super().training_command(scenario, candidate, workspace, artifacts)
            for name, value in candidate.details.execution.parameters.items():
                command.argv.extend(["--" + name.replace("_", "-"), str(value)])
            return command

    class ReadOnlyWorker:
        def run(self, request):
            if request.role == "implementer":
                import py_compile
                py_compile.compile(str(request.workspace / "train.py"), doraise=True)
            return AgentTaskResult(task_id=request.task_id, status="success", data={"result": {
                "decision": "ready", "summary": "Existing CLI consumes learning-rate", "evidence": ["model.json"],
                "blockers": [], "required_plan_changes": []}})

    with RunStore(tmp_path / "run") as store:
        shared = replace(services(config, store, ParameterAdapter()), runner=ReadOnlyWorker())
        execution = ExecutionModule(shared, register_methods(MethodRegistry()))
        baseline = plan(config, "baseline", kind="baseline").model_copy(update={"round_id": "000"})
        parent = execution.run(baseline, ResearchContext(run_dir=store.run_dir, round_id="000", scenario=config.scenario))
        assert parent.status == "success", parent.error
        context = ResearchContext(run_dir=store.run_dir, round_id="001", scenario=config.scenario, champion=parent)
        candidate = plan(config).model_copy(update={"parent_id": "baseline"})
        candidate.details.execution = ExecutionSpec(parameters={"learning_rate": .08})
        result = execution.run(candidate, context)
        assert result.status == "success", result.error
        assert result.code_version == parent.code_version
        assert any(e["kind"] == "generated_bytecode_cleaned" for e in store.events())
        assert len(result.attempts) == 1, "An ordinary import cache must not cause a research repair"
        assert result.metrics["mse"] < parent.metrics["mse"]
        assert result.attempts[0].evidence["research_execution"]["changed"]
        assert execution.run(candidate, context) == result
