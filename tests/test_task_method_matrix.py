"""Check the 28 workflow examples against each public source protocol without starting a run."""
import json
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.cli import main
from openrse.config import load_config
from openrse.contracts import MethodsConfig, SourceIntervention
from openrse.tasks import AUTORSE_ADAPTERS
from openrse.evolution.policy import fit
from openrse.tasks.acceptance import task_plan


CONFIGS = Path(__file__).resolve().parents[1] / "configs/tasks"


@pytest.mark.parametrize("task", AUTORSE_ADAPTERS)
def test_source_protocol_matrix_matches_launch_preflight(task, tmp_path):
    """Supply external research inputs; acceptance here only asserts configuration compatibility."""
    path, = CONFIGS.glob(f"{task}_*.yaml")
    base = load_config(path)
    # Exercise each individual selection independently of the template's other methods.
    base.methods = MethodsConfig(build_plan="decoding_plan") if task == "tiger" else MethodsConfig()
    base.harnesses = {}
    base.prepare_root = None
    base.scenario.protocol_id = "test-method-matrix"
    base.scenario.constraints = ["Keep the evaluation protocol fixed"]
    base.proposal_count = 1
    paper = tmp_path / "paper.md"
    paper.write_text("Fixture for testing explicit retrieval.", encoding="utf-8")
    base.scenario.knowledge_paths = [paper]
    checkpoint = tmp_path / "checkpoint.json"
    action = {"source_intervention": "trial"}
    checkpoint.write_text(json.dumps(fit([{"protocol": base.scenario.protocol_id,
        "action": action, "parent_score": 0.1, "gain": 0.01, "run": "source-history"}], base.scenario.protocol_id)))
    base.research_checkpoint = checkpoint
    assigned = {m for name in AUTORSE_ADAPTERS for m in task_plan(name)["assigned_methods"]}
    registry = build_registry()

    def check(config, blocked):
        rows = [row for row in registry.catalog(config.scenario)
                if row["kind"] == "atomic" and row["method_id"] in assigned]
        assert len(rows) == len(assigned) == 28
        assert {row["method_id"] for row in rows if not row["task_supported"]} == blocked
        for row in rows:
            step, method = row["step"], row["method_id"]
            selection = config.model_copy(deep=True)
            setattr(selection.methods, step, method)
            if method in blocked:
                with pytest.raises(ValueError, match=method):
                    registry.selected(selection)
            else:
                manifest = registry.selected(selection)
                assert any(entry["step"] == step and entry["method_id"] == method for entry in manifest)

    blocked = set()
    if task != "tiger":
        check(base, blocked)
        return

    trainable_plans = {"feature_plan", "model_plan", "training_plan"}
    check(base, trainable_plans)
    base.scenario.interventions = [SourceIntervention(
        intervention_id="trial", hypothesis="Compare a candidate", change_object="decoder",
        verification="Use the same public validation set",
    )]
    check(base, blocked | trainable_plans)
    base.scenario.training_mode = "retrain"
    base.methods.build_plan = "training_plan"
    check(base, blocked)
    base.scenario.interventions = []
    check(base, blocked)


def test_cli_catalog_reports_selected_protocol_without_starting_research(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path, = CONFIGS.glob("tiger_*.yaml")
    assert main(["methods", "--config", str(path)]) == 0
    rows = json.loads(capsys.readouterr().out)
    capability = {(row["step"], row["method_id"]): row["task_supported"] for row in rows}
    assert capability["build_plan", "decoding_plan"]
    assert not capability["build_plan", "default"]  # alias of training_plan
    assert not list(tmp_path.iterdir())
