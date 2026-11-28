"""Exercise the UI through HTTP and A's real small CPU workflow."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from openrse.config import load_config, save_config
from openrse.contracts import AppConfig, ScenarioSpec
from openrse.ui.app import artifact_text, make_server, workflow
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.budget import BudgetExceeded, BudgetLedger
from openrse.store import RunStore
from openrse.runtime.jobs import LocalJobRunner
from openrse.contracts import CommandSpec


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node for the workbench form")
def test_workbench_optional_model_defaults_survive_form_validation():
    page = Path(__file__).resolve().parents[1] / "src/openrse/ui/index.html"
    script = """
        const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
        const html = fs.readFileSync(process.argv[1], 'utf8');
        const fields = {};
        const context = {
            element: () => ({append() {}, set id(value) { fields[value] = this; }}),
            $: () => ({append() {}})
        };
        vm.runInNewContext(html.slice(html.indexOf('const fields='), html.indexOf('const composable=')), context);
        assert.equal(fields.temperature.required, false);
        assert.equal(fields.temperature.step, 'any');
        assert.equal(fields.max_cost.required, false);
        assert.equal(fields.calls.required, true);
    """
    subprocess.run([shutil.which("node"), "-e", script, str(page)], check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node for the workbench form")
@pytest.mark.parametrize("task", ["wukong", "onetrans"])
def test_workbench_preserves_canonical_harnesses_across_phases(task):
    from openrse.methods import build_registry
    from openrse.tasks import BUILTIN_TEMPLATES

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/tasks" / BUILTIN_TEMPLATES[task])
    fixture = {"methods": config.methods.model_dump(), "harnesses": config.harnesses,
               "prior_methods": config.acceptance.prior.methods if config.acceptance.prior else None,
               "catalog": build_registry().catalog()}
    script = """
        const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
        const fixture = JSON.parse(fs.readFileSync(0, 'utf8'));
        const html = fs.readFileSync(process.argv[1], 'utf8');
        const values = {config: 'task.yaml', definition: '{}', 'research-inputs': '{}', executor: 'local'};
        const context = {
            methodSelections: fixture.methods, methodCatalog: fixture.catalog,
            harnessOverrides: fixture.harnesses, fields: [],
            tasks: [{config: 'task.yaml', defaults: {prior_methods: fixture.prior_methods}}],
            $: id => ({value: values[id] || ''})
        };
        vm.createContext(context);
        vm.runInContext(html.slice(html.indexOf('function selectedLeaves('),
                                   html.indexOf('function harnessControls(')), context);
        vm.runInContext(html.slice(html.indexOf('function setupPayload('),
                                   html.indexOf('function validForm(')), context);
        const sent = JSON.parse(JSON.stringify(context.setupPayload()));
        assert.deepEqual(sent.harnesses, fixture.harnesses);
        assert.deepEqual(sent.methods, fixture.methods);
    """
    subprocess.run([shutil.which("node"), "-e", script, str(root / "src/openrse/ui/index.html")],
                   input=json.dumps(fixture), text=True, check=True)


@pytest.fixture
def workbench(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples/toy_recommender"
    config = AppConfig(scenario=ScenarioSpec(repository=source, python=sys.executable), run_root=tmp_path / "runs")
    directory = tmp_path / "runs" / "cpu-test"
    ResearchOrchestrator(config, directory).run()
    (tmp_path / "configs/tasks").mkdir(parents=True)
    save_config(config, tmp_path / "configs/tasks/demo.yaml")
    server = make_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield tmp_path, server, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def request(base, path, body=None, origin=None):
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    req = Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def test_ui_reads_steps_trends_and_artifacts(workbench):
    root, _, base = workbench
    assert request(base, "/health")["ok"]
    assert request(base, "/api/runs")[0]["id"] == "cpu-test"
    data = request(base, "/api/workflow?run=cpu-test&round=2&node=apply_update")
    assert len(data["statuses"]) == 13
    assert set(data["statuses"].values()) == {"success"}
    assert data["detail"]["output"]["after_version"] == 2
    assert len(data["trends"]) == 3
    assert "memory-exp-001" in json.dumps(data["context"])
    assert request(base, "/api/artifact?run=cpu-test&file=rounds/002/plan.json")["text"]
    with pytest.raises(ValueError):
        artifact_text(root / "runs/cpu-test", "../../configs/tasks/demo.yaml")
    with pytest.raises(HTTPError) as error:
        request(base, "/api/workflow?run=..")
    assert error.value.code == 400


def test_ui_lists_nested_runs_and_opens_their_details(workbench):
    root, _, base = workbench
    name = "refactor-20261127/tiger"
    nested = root / "runs" / name
    nested.parent.mkdir()
    shutil.copytree(root / "runs/cpu-test", nested)

    runs = request(base, "/api/runs")
    assert {run["id"] for run in runs} == {"cpu-test", name}
    detail = request(base, "/api/workflow?run=refactor-20261127%2Ftiger&round=2&node=apply_update")
    assert detail["run"]["id"] == name
    assert detail["statuses"]["apply_update"] == "success"
    assert request(base, "/api/artifact?run=refactor-20261127%2Ftiger&file=rounds/002/plan.json")["text"]
    comparison = request(base, "/api/compare?a=cpu-test&b=refactor-20261127%2Ftiger")
    assert [run["id"] for run in comparison["runs"]] == ["cpu-test", name]

    for invalid in ("refactor-20261127%2F..%2Fcpu-test", "refactor-20261127%2F%2Ftiger",
                    "refactor-20261127%5Ctiger"):
        with pytest.raises(HTTPError) as error:
            request(base, "/api/workflow?run=" + invalid)
        assert error.value.code == 400


def test_ui_stops_nested_acceptance_phases(workbench):
    root, _, base = workbench
    parent = root / "runs/refactor-20261127/tiger"
    parent.parent.mkdir()
    shutil.copytree(root / "runs/cpu-test", parent)
    with RunStore(parent) as store:
        store.set("status", "running")
    (parent / ".acceptance-owner").write_text(str(parent), encoding="utf-8")
    phase = parent.with_name("tiger-estimate")
    phase.mkdir()
    (phase / ".acceptance-owner").write_text(str(parent), encoding="utf-8")
    (parent / "acceptance.json").write_text(json.dumps({"phases": [
        {"label": "main", "status": "running"}, {"label": "estimate", "status": "running"}]}),
        encoding="utf-8")

    request(base, "/api/stop", {"run": "refactor-20261127/tiger"})
    assert (parent / "cancel.requested").is_file()
    assert (phase / "cancel.requested").is_file()


def test_unreadable_run_database_does_not_break_workbench(workbench):
    root, _, base = workbench
    damaged = root / "runs" / "unreadable"
    damaged.mkdir()
    (damaged / "state.sqlite").write_bytes(b"invalid SQLite contents")

    assert [run["id"] for run in request(base, "/api/runs")] == ["cpu-test"]
    assert request(base, "/api/workflow?run=cpu-test")["run"]["status"] == "completed"
    with pytest.raises(HTTPError) as error:
        request(base, "/api/workflow?run=unreadable")
    assert error.value.code == 503
    assert json.load(error.value)["error"]


def test_ui_preflight_failure_creates_no_run_and_cross_origin_is_rejected(workbench, monkeypatch):
    root, _, base = workbench
    config_file = root / "configs/tasks/live.yaml"
    config = load_config(root / "configs/tasks/demo.yaml")
    config.model.backend = "litellm"
    config.model.model_name = "openai/test"
    config.model.api_key_env = "UI_TEST_MISSING_KEY"
    monkeypatch.delenv("UI_TEST_MISSING_KEY", raising=False)
    save_config(config, config_file)
    before = set((root / "runs").iterdir())
    with pytest.raises(HTTPError) as error:
        request(base, "/api/start", {"config": "configs/tasks/live.yaml"})
    assert error.value.code == 400
    assert set((root / "runs").iterdir()) == before
    with pytest.raises(HTTPError) as error:
        request(base, "/api/start", {"config": "configs/tasks/demo.yaml"}, "https://untrusted.example")
    assert error.value.code == 403


def test_ui_starts_real_worker_and_observes_completion(workbench):
    root, _, base = workbench
    payload = {"config": "configs/tasks/demo.yaml", "rounds": 1, "calls": 100, "round_calls": 50,
               "goal": "UI configured experiment", "proposal_count": 2,
               "agent_step_limit": 12, "agent_timeout": 120, "command_timeout": 90,
               "wall_time_seconds": 300, "max_cost": 3,
               "methods": {"resolve_scope": "open", "retrieve_knowledge": ["task_diagnostics", "historical_experience"]}}
    before = set((root / "runs").iterdir())
    checked = request(base, "/api/preflight", payload)
    assert checked["ok"] and checked["budget"]["max_cost"] == 3
    assert checked["budget"]["max_calls_per_round"] == 50
    assert set((root / "runs").iterdir()) == before
    started = request(base, "/api/start", payload)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        detail = request(base, "/api/workflow?run=" + started["run"])
        if detail["run"]["status"] == "completed":
            assert detail["run"]["summary"]["candidate_experiments"]["evaluated"] == 1
            saved = load_config(root / "runs" / started["run"] / "config.resolved.yaml")
            assert saved.scenario.goal == payload["goal"]
            assert saved.methods.retrieve_knowledge == payload["methods"]["retrieve_knowledge"]
            assert saved.agent_step_limit == 12 and saved.proposal_count == 2
            assert saved.scenario.command_timeout == 90
            assert saved.budget.max_cost == 3
            break
        time.sleep(0.1)
    else:
        pytest.fail("UI worker did not complete the real CPU workflow")


def test_workbench_config_catalog_and_invalid_combinations(workbench):
    root, _, base = workbench
    catalog = request(base, "/api/tasks")
    template = next(t for t in catalog if t["config"] == "configs/tasks/demo.yaml")
    assert len(template["defaults"]["methods"]) == 13
    assert "api_key_env" not in template["defaults"]["model"]
    before = set((root / "runs").iterdir())
    invalid = [
        {"methods": {"select_proposal": "probe_screening"}},
        {"methods": {"resolve_scope": ["open", "constrained"]}},
        {"methods": {"retrieve_knowledge": ["default", "task_diagnostics"]}},
        {"methods": {"retrieve_knowledge": []}},
        {"methods": {"unknown_step": "default"}},
        {"rounds": True}, {"temperature": -1}, {"max_cost": 0},
        {"agent_step_limit": 0}, {"repository": "arbitrary"},
    ]
    for values in invalid:
        for endpoint in ("/api/preflight", "/api/start"):
            with pytest.raises(HTTPError) as error:
                request(base, endpoint, {"config": "configs/tasks/demo.yaml", **values})
            assert error.value.code == 400
    assert set((root / "runs").iterdir()) == before


def test_workbench_uses_public_templates_for_catalog_preflight_and_start(workbench, monkeypatch):
    root, _, base = workbench
    source = Path(__file__).resolve().parents[1] / "configs/tasks"
    shutil.copytree(source, root / "configs/tasks", dirs_exist_ok=True)
    shutil.copytree(source.parents[1] / "sources/papers/intsr", root / "sources/papers/intsr")
    demo = root / "configs/tasks/demo.yaml"
    shutil.copyfile(demo, root / "configs/tiger_beauty.yaml")
    (root / "configs/recipes").mkdir()
    shutil.copyfile(demo, root / "configs/recipes/recipe.yaml")

    python = root / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.delenv("OPENRSE_TASK_PYTHON", raising=False)
    monkeypatch.setattr("openrse.ui.app.check_model", lambda config: None)
    monkeypatch.setattr("openrse.runtime.environment.check_bash", lambda: None)
    monkeypatch.setattr("openrse.config.check_task_runtime", lambda config: None)

    before = set((root / "runs").iterdir())
    catalog = request(base, "/api/tasks")
    assert {entry["config"] for entry in catalog} == {
        path.relative_to(root).as_posix() for path in (root / "configs/tasks").glob("*.yaml")
    }
    public = [entry for entry in catalog if entry["backend"] == "litellm"]
    assert {entry["adapter"] for entry in public} == {"tiger", "hstu", "wukong", "rankmixer", "intsr", "onetrans"}
    assigned = []
    for entry in public:
        assert entry["ready"] and entry["prepare_on_run"]
        template = load_config(root / entry["config"])
        assert entry["defaults"]["harnesses"] == template.harnesses
        assert entry["defaults"]["prior_methods"] == (
            template.acceptance.prior.methods if template.acceptance.prior else None)
        checked = request(base, "/api/preflight", {"config": entry["config"]})
        assert checked["ok"] and checked["task"] == entry["label"]
        phases = checked["schedule"]["phases"]
        assert [phase["label"] for phase in phases] == ["main"]
        assert all(len(phase["methods"]) == 13 for phase in phases)
        assert phases[-1]["methods"] == checked["methods"] and phases[-1]["label"] == "main"
        assigned.extend(checked["schedule"]["assigned_methods"])
    assert len(assigned) == len(set(assigned)) == 28
    custom = request(base, "/api/preflight", {"config": "configs/tasks/hstu_beauty.yaml",
                                             "methods": {"implement_and_check": "default"}})
    assert "intent_verification" not in custom["schedule"]["assigned_methods"]
    with pytest.raises(HTTPError) as invalid_override:
        request(base, "/api/preflight", {"config": "configs/tasks/hstu_beauty.yaml",
            "methods": {"implement_and_check": "default"},
            "harnesses": {"implement_and_check.intent_verification": "mini_swe"}})
    assert invalid_override.value.code == 400
    for requested in ("tiger_beauty.yaml", "configs/tiger_beauty.yaml", "configs/recipes/recipe.yaml"):
        for endpoint in ("/api/preflight", "/api/start"):
            with pytest.raises(HTTPError) as error:
                request(base, endpoint, {"config": requested})
            assert error.value.code == 400
    assert not (root / "tasks").exists()
    assert set((root / "runs").iterdir()) == before

    launches = []

    def fake_launch(argv, **kwargs):
        launches.append(argv)
        return SimpleNamespace(pid=123)

    monkeypatch.setattr("openrse.ui.app.subprocess.Popen", fake_launch)
    started = request(base, "/api/start", {"config": "configs/tasks/hstu_beauty.yaml", "rounds": 1,
                                            "definition": {"executor": "docker"}})
    assert not any((root / "runs" / started["run"]).iterdir())
    saved_path = root / "runs/.launches" / started["run"] / "config.requested.yaml"
    saved = load_config(saved_path)
    assert len(saved.acceptance.assigned) == 5
    assert saved.scenario.adapter == "hstu"
    assert saved.scenario.executor == "docker"
    assert saved.scenario.repository == root / "tasks/hstu/source"
    assert saved.prepare_root == root
    assert saved.scenario.python == str(python)
    assert saved.budget.max_rounds == 1
    assert saved.harnesses == load_config(root / "configs/tasks/hstu_beauty.yaml").harnesses
    assert launches[0][launches[0].index("--config") + 1] == str(saved_path)


def test_ui_shows_active_proposal_before_plan_creates_round_directory(workbench):
    root, _, base = workbench
    with RunStore(root / "runs/cpu-test") as store:
        store.set("step:003:generate_proposals", {"status": "running", "method": {}})
        store.record_step("003", "generate_proposals", "running")
    assert not (root / "runs/cpu-test/rounds/003").exists()
    data = request(base, "/api/workflow?run=cpu-test&node=generate_proposals")
    assert data["number"] == 3
    assert data["statuses"]["generate_proposals"] == "running"


def test_ui_reads_initializing_database_without_exposing_partial_schema(workbench):
    import sqlite3

    root, _, base = workbench
    directory = root / "runs/initializing"
    directory.mkdir()
    save_config(load_config(root / "configs/tasks/demo.yaml"), directory / "config.requested.yaml")
    with sqlite3.connect(directory / "state.sqlite") as connection:
        connection.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    detail = request(base, "/api/workflow?run=initializing")
    assert detail["run"]["status"] == "queued"
    assert detail["run"]["task"] != "初始化中"
    assert set(detail["statuses"].values()) == {"pending"}

    with RunStore(directory) as store:
        store.set("status", "running")
        store.record_step("001", "resolve_scope", "running")
    detail = request(base, "/api/workflow?run=initializing")
    assert detail["run"]["status"] == "running"
    assert detail["number"] == 1
    assert detail["statuses"]["resolve_scope"] == "running"


def test_stop_request_cancels_actual_command_without_waiting_for_timeout(tmp_path):
    directory = tmp_path / "cancelled"
    with RunStore(directory) as store:
        ledger = BudgetLedger(store, wall_time_seconds=60)
        timer = threading.Timer(0.4, lambda: (directory / "cancel.requested").touch())
        timer.start()
        started = time.monotonic()
        try:
            with pytest.raises(BudgetExceeded, match="cancellation"):
                LocalJobRunner(ledger).run(CommandSpec(argv=[sys.executable, "-c", "import time; time.sleep(30)"],
                    cwd=tmp_path, timeout_seconds=40), directory / "job")
        finally:
            timer.join()
        assert time.monotonic() - started < 10
        receipt = json.loads((directory / "job/receipt.json").read_text())
        assert receipt["status"] == "interrupted"
        with pytest.raises(BudgetExceeded, match="cancellation"):
            ledger.check()


def test_baseline_cli_does_not_require_or_call_api(tmp_path, monkeypatch):
    from openrse.cli import main
    config = AppConfig(scenario=ScenarioSpec(repository=Path(__file__).resolve().parents[1] / "examples/toy_recommender",
        python=sys.executable), run_root=tmp_path / "runs")
    config.model.backend = "litellm"
    config.model.model_name = "openai/test-model"
    config.model.api_key_env = "MISSING_BASELINE_KEY"
    monkeypatch.delenv("MISSING_BASELINE_KEY", raising=False)
    path = tmp_path / "baseline.yaml"
    save_config(config, path)
    assert main(["baseline", "--config", str(path)]) == 0
    summary = json.loads(next((tmp_path / "runs").glob("*/final/summary.json")).read_text())
    assert summary["stop_reason"] == "baseline_only"
    assert summary["budget"]["calls"] == 0
    assert summary["candidate_experiments"]["planned"] == 0
