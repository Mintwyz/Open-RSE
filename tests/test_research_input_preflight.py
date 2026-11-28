"""Preflight must reject inputs before planning and rebind portable protocols on launch."""
import json
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.cli import main
from openrse.config import load_config, preview_definition, save_config
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore
from openrse.ui.app import Workbench


PROJECT = Path(__file__).resolve().parents[1]


def config(task):
    from openrse.tasks.acceptance import task_plan

    config = load_config(next((PROJECT / "configs/tasks").glob(task + "_*.yaml")))
    # These protocol checks exercise the main study with supplied prior artifacts.
    config.harnesses = task_plan(task, config)["phases"][-1]["harnesses"]
    return config


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def checkpoint(protocol):
    from openrse.evolution.policy import fit
    return fit([{"protocol": protocol, "run": "independent", "action": {"learning_rate": 0.1},
                 "parent_score": 0.5, "gain": 0.1}], protocol)


def test_missing_knowledge_rejected_consistently_before_run(tmp_path, capsys):
    cfg = load_config(PROJECT / "configs/demo.yaml")
    cfg.methods.retrieve_knowledge = "paper_retrieval"
    cfg.scenario.knowledge_paths = [tmp_path / "missing.md"]
    destination = tmp_path / "configs/tasks/demo.yaml"
    destination.parent.mkdir(parents=True)
    save_config(cfg, destination)
    assert main(["doctor", "--config", str(destination)]) == 1
    assert "Missing knowledge source" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Missing knowledge source"):
        Workbench(tmp_path).prepare({"config": "configs/tasks/demo.yaml"})
    directory = tmp_path / "never-started"
    with pytest.raises(ValueError, match="Missing knowledge source"):
        ResearchOrchestrator(cfg, directory).run()
    assert not (directory / "state.sqlite").exists()
    cfg.methods.retrieve_knowledge = "task_diagnostics"
    build_registry().selected(cfg)


def test_rankmixer_memory_requires_completed_matching_task_and_protocol(tmp_path):
    cfg = config("rankmixer")
    cfg.prepare_root = None
    cfg.memory_source = tmp_path / "prior"
    with pytest.raises(ValueError, match="journal"):
        build_registry().selected(cfg)
    with RunStore(cfg.memory_source) as store:
        store.set("config", cfg.model_dump(mode="json"))
        store.set("status", "running")
        with pytest.raises(ValueError, match="completed"):
            build_registry().selected(cfg)
        store.set("status", "completed")
        build_registry().selected(cfg)
        cfg.scenario.protocol_id = "different"
        with pytest.raises(ValueError, match="protocol mismatch"):
            build_registry().selected(cfg)
        cfg.scenario.task_id = "different"
        with pytest.raises(ValueError, match="same task"):
            build_registry().selected(cfg)


def test_checkpoint_protocol_rechecked_after_real_preparation_boundary(tmp_path, monkeypatch):
    cfg = config("onetrans")
    cfg.scenario.execution = type(cfg.scenario.execution)()  # Historical unbounded fixture.
    cfg.prepare_root = tmp_path
    cfg.scenario.repository = tmp_path / "tasks/onetrans/source"
    cfg.scenario.task_manifest = tmp_path / "tasks/onetrans/task.json"
    cfg.methods.generate_proposals = "learned_generation"
    cfg.methods.apply_update = ["context_memory", "research_model"]
    protocol = "autorse-isolated-v4/onetrans/seed2024/" + "1"*64 + "/" + "2"*64
    cfg.research_checkpoint = write(tmp_path / "checkpoint", checkpoint(protocol))
    cfg.policy_observations = write(tmp_path / "observations", [{"run":"prior", "protocol":protocol,
                                    "action":{"learning_rate":0.1}, "gain":0.1, "parent_score":0.5}])
    build_registry().selected(cfg)
    assert preview_definition(cfg)["research_input_protocol_check"] == "exact_match_after_preparation"
    bound = cfg.model_copy(deep=True)
    bound.prepare_root = None
    bound.scenario.protocol_id = protocol[:-1] + "3"
    monkeypatch.setattr("openrse.orchestrator.check_model", lambda _: None)
    monkeypatch.setattr("openrse.tasks.autorse.prepare.prepare_for_run", lambda _: bound)
    monkeypatch.setattr("openrse.orchestrator.check_executor_platform", lambda _: None)
    monkeypatch.setattr("openrse.orchestrator.check_task_runtime", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="research_checkpoint protocol mismatch"):
        ResearchOrchestrator(cfg, tmp_path / "candidate").run()
    assert not (tmp_path / "candidate/state.sqlite").exists()


@pytest.mark.parametrize("task", ["rankmixer", "onetrans"])
def test_portable_source_rejects_old_external_evidence_unless_old_protocol_selected(tmp_path, task):
    cfg = config(task)
    cfg.scenario.execution = type(cfg.scenario.execution)()  # Historical unbounded fixture.
    cfg.prepare_root = tmp_path
    cfg.scenario.repository = tmp_path / "tasks" / task / "source"
    cfg.scenario.task_manifest = cfg.scenario.repository.parent / "task.json"
    old = f"autorse-isolated-v3/{task}/seed2024/" + "1" * 64 + "/" + "2" * 64
    if task == "rankmixer":
        cfg.memory_source = tmp_path / "previous"
        prior = cfg.model_copy(deep=True)
        prior.scenario.protocol_id = old
        with RunStore(cfg.memory_source) as store:
            store.set("config", prior.model_dump(mode="json"))
            store.set("status", "completed")
    else:
        cfg.methods.generate_proposals = "learned_generation"
        cfg.methods.apply_update = ["context_memory", "research_model"]
        cfg.research_checkpoint = write(tmp_path / "checkpoint", checkpoint(old))
        cfg.policy_observations = write(tmp_path / "observations", [{"run": "previous", "protocol": old,
                                        "action": {"learning_rate": 0.1}, "gain": 0.1, "parent_score": 0.5}])
    with pytest.raises(ValueError, match="requires autorse-isolated-v4, found autorse-isolated-v3"):
        build_registry().selected(cfg)
    cfg.scenario.protocol_id = old
    build_registry().selected(cfg)


@pytest.mark.parametrize("target", ["weights", "mixed_protocol", "nonfinite_gain", "empty_history"])
def test_onetrans_rejects_unusable_policy_inputs(tmp_path, target):
    cfg = config("onetrans")
    cfg.prepare_root = None
    cfg.methods.generate_proposals = "learned_generation"
    cfg.methods.apply_update = ["context_memory", "research_model"]
    protocol = cfg.scenario.protocol_id
    model = checkpoint(protocol)
    if target == "weights":
        model["weights"] = []
    cfg.research_checkpoint = write(tmp_path / "model", model)
    row = {"run":"independent", "protocol":protocol, "action":{"learning_rate":0.1},
           "parent_score":0.5, "gain":0.1}
    others = [row | {"protocol":"other"}] if target == "mixed_protocol" else []
    if target == "nonfinite_gain":
        row["gain"] = float("nan")
    cfg.policy_observations = write(tmp_path / "history", [] if target == "empty_history" else [row, *others])
    with pytest.raises(ValueError, match="research_checkpoint|policy_observations"):
        build_registry().selected(cfg)


@pytest.mark.parametrize("available", [True, False])
def test_named_intsr_consumes_upstream_document_after_workspace_relocation(tmp_path, monkeypatch, available):
    from openrse.tasks import acceptance

    cfg = config("intsr")
    cfg.scenario.knowledge_paths = []  # Exercise the explicit legacy task-document fallback.
    cfg.prepare_root = None
    cfg.scenario.repository = tmp_path / "prepared/versions/content-hash/source"
    cfg.scenario.task_manifest = tmp_path / "prepared/task.json"
    cfg.scenario.task_manifest.parent.mkdir(parents=True)
    environment = tmp_path / "upstream/benchmark/tasks/intsr_task/environment"
    baseline = environment / "baseline"
    baseline.mkdir(parents=True)
    paper = environment / "README.md"
    if available:
        paper.write_text("Independent upstream task description", encoding="utf-8")
    write(cfg.scenario.task_manifest, {"task": "intsr", "baseline": str(baseline)})

    def before_execution(self):
        assert self.config.scenario.knowledge_paths == [paper]
        build_registry().selected(self.config)
        raise RuntimeError("verified named input")

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", before_execution)
    expected = (RuntimeError, "verified named input") if available else (ValueError, "Missing knowledge source")
    with pytest.raises(expected[0], match=expected[1]):
        acceptance.run_task("intsr", cfg, tmp_path / "named")
