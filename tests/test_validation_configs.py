"""Validate the six production task templates without running jobs."""

import os
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.config import load_config, preview_definition
from openrse.evolution.policy import fit
from openrse.store import RunStore
from openrse.tasks import BUILTIN_TEMPLATES
from openrse.tasks.acceptance import preview_task
from openrse.tasks.autorse import prepare
from openrse.tasks.autorse.adapter import protocol_id
from openrse.tasks.autorse.execution import execution_protocol_id
from openrse.tasks.autorse.provenance import SOURCE_LAYOUTS, default_source_protocol, file_hash
from openrse.tasks.hstu import spec as hstu
from openrse.runtime.workspace import source_digest
from openrse.workflow import write_json


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/tasks"


def test_canonical_configs_cover_all_28_instances_and_keep_the_declared_phases():
    assert {path.name for path in CONFIGS.glob("*.yaml")} == set(BUILTIN_TEMPLATES.values())
    covered = set()
    for task, name in BUILTIN_TEMPLATES.items():
        config = load_config(CONFIGS / name)
        plan = preview_task(config)
        assert config.scenario.adapter == task
        assert config.model.backend == "litellm"
        phases = [(phase["label"], phase["rounds"]) for phase in plan["phases"]]
        assert phases == [("main", 2)]
        covered.update(plan["assigned_methods"])
    expected = {entry["method_id"] for entry in build_registry().catalog()
                if entry["kind"] == "atomic" and entry["method_id"] not in {"default", "decoding_plan"}}
    assert len(expected) == 28
    assert covered == expected


@pytest.mark.parametrize("prepared_manifest", [False, True])
def test_learned_config_reads_completed_prepared_history_and_execution_protocol(tmp_path, prepared_manifest):
    cfg = load_config(CONFIGS / BUILTIN_TEMPLATES["hstu"])
    # Exercise explicit historical inputs and bounded execution through synthetic receipts.
    cfg.acceptance = None
    cfg.methods.generate_proposals = "learned_generation"
    cfg.harnesses.pop("generate_proposals.evidence_reasoning", None)
    cfg.scenario.execution.max_optimizer_steps = 200
    cfg.scenario.execution.training_user_limit = 2048
    cfg.prepare_root = tmp_path
    cfg.scenario.repository = tmp_path / "tasks/hstu/source"
    cfg.scenario.task_manifest = tmp_path / "tasks/hstu/task.json"
    cfg.memory_source = tmp_path / "history"
    cfg.research_checkpoint = cfg.memory_source / "policies/bootstrap/checkpoint.json"
    cfg.policy_observations = cfg.memory_source / "policies/observations.json"
    with pytest.raises(ValueError, match="journal"):
        build_registry().selected(cfg)

    version = default_source_protocol("hstu")
    manifest = {"task": "hstu", "source_protocol": version, "source_mode": "source",
                "data_sha256": "1" * 64, "source_sha256": "2" * 64, "platform": os.name}
    base_protocol = protocol_id(manifest)
    manifest["protocol_id"] = base_protocol
    actual_protocol = execution_protocol_id(base_protocol, cfg.scenario.execution)
    assert "/execution-" in actual_protocol
    prior = cfg.model_copy(deep=True)
    prior.prepare_root = None
    prior.scenario.task_id = f"{hstu.TASK}-{hstu.DATASET}"
    prior.scenario.protocol_id = actual_protocol
    row = {"run": "history", "experiment": "exp-001", "protocol": actual_protocol,
           "action": {"change_object": "attention"}, "parent_score": 0.01, "gain": 0.001,
           "proposal": {"change_object": "attention", "hypothesis": "Test attention", "verification": "Observe forward use"}}
    with RunStore(cfg.memory_source) as store:
        store.set("config", prior.model_dump(mode="json"))
        store.set("status", "completed")
    write_json(cfg.research_checkpoint, fit([row], actual_protocol))
    write_json(cfg.policy_observations, [row])

    if prepared_manifest:
        prepared_source = tmp_path / "source-fixture"
        prepared_source.mkdir()
        (prepared_source / "train.py").write_text("# Fixture source only.\n", encoding="utf-8")
        prepared_hash = source_digest(prepared_source)
        directory = tmp_path / "tasks/hstu" / (SOURCE_LAYOUTS[version] + prepared_hash)
        directory.mkdir(parents=True)
        prepared_source.rename(directory / "source")
        manifest.update(prepared_source=str(directory / "source"), prepared_sha256=prepared_hash)
        write_json(directory / "task.json", manifest)
        write_json(directory.parent / "current-source.json", {
            "prepared_sha256": prepared_hash, "protocol_id": base_protocol,
            "preparation_sha256": prepare.preparation_fingerprint(),
        })

    preview = preview_definition(cfg)
    assert preview["protocol_binding"] == ("prepared_manifest" if prepared_manifest else "on_prepare")
    if prepared_manifest:
        assert preview["protocol_id"] == actual_protocol
    selected = build_registry().selected(cfg)
    generation = next(entry for entry in selected if entry["step"] == "generate_proposals")
    assert generation["method_id"] == "learned_generation"
    # The same artifacts must remain valid after B binds the actual protocol.
    bound = cfg.model_copy(deep=True)
    bound.prepare_root = None
    bound.scenario.protocol_id = actual_protocol
    build_registry().selected(bound)
    bound.scenario.protocol_id = actual_protocol[:-1] + ("0" if actual_protocol[-1] != "0" else "1")
    with pytest.raises(ValueError, match="protocol mismatch"):
        build_registry().selected(bound)
    # A different formal budget cannot silently reuse A's history, with or without
    # an existing local preparation pointer. Probe budgets do not redefine formal history.
    cfg.scenario.execution.max_optimizer_steps = 201
    with pytest.raises(ValueError, match="protocol mismatch|Unexpected HSTU evaluation protocol"):
        build_registry().selected(cfg)
