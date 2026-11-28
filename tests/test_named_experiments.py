"""The product command changes only its task name across all six public tasks."""

import os
import sys
import json

import pytest

from openrse.cli import main
from openrse.orchestrator import ResearchOrchestrator
from openrse.tasks import AUTORSE_ADAPTERS, BUILTIN_TEMPLATES, acceptance
from openrse.tasks.autorse.prepare import task_interpreter


@pytest.mark.parametrize("task", sorted(AUTORSE_ADAPTERS))
def test_named_launch_uses_task_yaml_and_live_backend(tmp_path, monkeypatch, task):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENRSE_TASK_PYTHON", sys.executable)
    launches = []

    def record(task_name, config, directory):
        launches.append(config.model_dump(mode="json"))
        assert task_name == task == config.scenario.adapter
        assert config.acceptance.assigned
        assert config.scenario.executor == "local"
        assert config.model.backend == "litellm"
        assert config.model.model_name == "openai/deepseek-v4.1-flash"
        assert config.scenario.python == sys.executable
        assert config.prepare_root == tmp_path
        assert directory.parent == tmp_path / "runs"
        return {"ok": True, "observed": 0, "assigned": len(config.acceptance.assigned),
                "provider_responses": 0, "provider_attempts": 0, "run_dir": directory}

    monkeypatch.setattr(ResearchOrchestrator, "run", lambda *a, **kw: pytest.fail("skipped task stages"))
    monkeypatch.setattr(acceptance, "run_task", record)
    assert main(["run", task]) == 0
    assert main(["run", "--config", str(tmp_path / "configs/tasks" / BUILTIN_TEMPLATES[task])]) == 0
    assert len(launches) == 2 and launches[0] == launches[1]


def test_plan_lists_each_task_and_all_examples_without_launching(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(acceptance, "run_task", lambda *a: pytest.fail("plan started a study"))
    assert main(["run", "--plan"]) == 0
    heading, *lines = capsys.readouterr().out.strip().splitlines()
    assert heading == "6 tasks | 28 distinct workflow instances"
    output = "\n".join(lines)
    for task in AUTORSE_ADAPTERS:
        assert f"| {task} | main | 2 |" in output
    assert "evidence_reasoning [D]" in output
    assert "task_diagnostics [M]" in output
    assert "probe_screening [P]" in output
    assert "| wukong | estimate |" not in output
    assert "| independent |" not in output
    assert not list(tmp_path.iterdir())


def test_documented_task_matrix_matches_the_current_configurations():
    from pathlib import Path
    from openrse.cli import task_matrix

    document = (Path(__file__).resolve().parents[1] / "WORKFLOW.md").read_text(encoding="utf-8")
    table = document.split("<!-- task-matrix:start -->\n", 1)[1].split("\n<!-- task-matrix:end -->", 1)[0]
    assert table == task_matrix()


@pytest.mark.parametrize("task", ["wukong", "onetrans"])
def test_baseline_uses_main_phase_harnesses_from_the_same_task_yaml(task, tmp_path, monkeypatch):
    from openrse.methods import build_registry
    from openrse.tasks.autorse.prepare import load_task_template

    monkeypatch.chdir(tmp_path)
    config = load_task_template(tmp_path, task)
    expected = acceptance.task_plan(task, config)["phases"][-1]["harnesses"]
    calls = []

    def baseline(controller, *, baseline_only=False):
        assert baseline_only
        assert controller.config.acceptance is None
        assert controller.config.harnesses == expected
        build_registry().selected(controller.config, baseline_only=True)
        calls.append(task)
        return {"controller_status": "completed"}

    monkeypatch.setattr(ResearchOrchestrator, "run", baseline)
    path = tmp_path / "configs/tasks" / BUILTIN_TEMPLATES[task]
    assert main(["baseline", "--config", str(path)]) == 0
    assert calls == [task]


def test_custom_template_launches_by_name_and_accepts_executor_override(tmp_path, monkeypatch, capsys):
    from openrse.tasks.autorse.prepare import load_task_template
    from openrse.config import save_config
    monkeypatch.chdir(tmp_path)
    config = load_task_template(tmp_path, "hstu")
    config.acceptance = None
    config.scenario.goal = "Compare candidate depth on a new split"
    save_config(config, tmp_path / "configs/tasks/hstu_depth.yaml")
    assert main(["run", "hstu_depth", "--executor", "docker", "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["goal"], plan["executor"]) == (config.scenario.goal, "docker")
    assert main(["run", "hstu", "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["goal"] != config.scenario.goal
    assert not (tmp_path / "runs").exists()


def test_six_ordinary_commands_reach_all_assigned_instances(tmp_path, monkeypatch, capsys):
    from openrse.methods import build_registry
    monkeypatch.chdir(tmp_path)
    planned = []
    for task in BUILTIN_TEMPLATES:
        assert main(["run", task, "--plan"]) == 0
        preview = json.loads(capsys.readouterr().out)
        leaves = set()
        for phase in preview["phases"]:
            assert len(phase["methods"]) == 13
            assert phase["rounds"] > 0
            for method in phase["methods"]:
                leaves.update(acceptance._leaves(method, "method_id"))
        assert set(preview["assigned_methods"]) <= leaves
        planned.extend(preview["assigned_methods"])
    catalog = {m["method_id"] for m in build_registry().catalog()
               if m["kind"] == "atomic" and m["method_id"] not in {"default", "decoding_plan"}}
    assert len(planned) == len(set(planned)) == 28 and set(planned) == catalog
    assert not (tmp_path / "runs").exists()


def test_installed_adapter_uses_standard_factory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from openrse import tasks
    from openrse.config import load_config
    plugin = object()
    def entries(*, group, name):
        assert (group, name) == ("openrse.task_adapters", "custom")
        return [SimpleNamespace(load=lambda: lambda: plugin)]
    monkeypatch.setattr(tasks, "entry_points", entries)
    path = tmp_path / "custom.yaml"
    path.write_text("scenario: {repository: ., adapter: custom}", encoding="utf-8")
    assert tasks.get_adapter(load_config(path).scenario.adapter) is plugin


@pytest.mark.skipif(os.name != "nt", reason="Native Windows lacks the required NCCL launcher")
@pytest.mark.parametrize("task", ["rankmixer", "onetrans"])
def test_windows_local_nccl_request_fails_before_preparation(task, tmp_path, monkeypatch, capsys):
    from openrse.tasks.autorse import prepare
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare, "public_tree", lambda *_: pytest.fail("unexpected download"))
    monkeypatch.setattr("openrse.orchestrator.check_model", lambda *_: pytest.fail("unexpected model check"))
    assert main(["run", task]) == 1
    assert f"openrse run {task} --executor docker" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_task_python_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENRSE_TASK_PYTHON", raising=False)
    assert task_interpreter(tmp_path, sys.executable) == sys.executable
    local = tmp_path / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    local.parent.mkdir(parents=True)
    local.touch()
    assert task_interpreter(tmp_path, sys.executable) == str(local)
    monkeypatch.setenv("OPENRSE_TASK_PYTHON", sys.executable)
    assert task_interpreter(tmp_path, sys.executable) == sys.executable
    assert task_interpreter(tmp_path, sys.executable, local) == str(local)
    with pytest.raises(ValueError, match="Task Python does not exist"):
        task_interpreter(tmp_path, sys.executable, tmp_path / "missing")
