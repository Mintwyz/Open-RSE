"""Research agents must distinguish internal monitor scores from formal evidence."""

import pytest

from openrse.contracts import ScenarioSpec
from openrse.tasks import get_adapter


@pytest.mark.parametrize("task,monitor_source,formal_source", [
    ("hstu", "train_sequences", "validation/"),
    ("tiger", "train_sequences", "validation/"),
    ("rankmixer", "train/", "val/"),
    ("wukong", "train_data.csv", "validation_data.csv"),
    ("onetrans", "samples_train.parquet", "samples_val.parquet"),
    ("intsr", "rec_train,src_train", "rec_val,src_val"),
])
def test_source_context_exposes_distinct_monitor_and_formal_identities(
    task, monitor_source, formal_source, tmp_path
):
    adapter = get_adapter(task)
    scenario = ScenarioSpec(adapter=task, repository=tmp_path, source_mode="source", protocol_id="frozen/execution-identity")
    adapter.scenario = scenario
    adapter.manifest = {"data_sha256": "frozen-dataset", "validation_samples": "frozen-row-manifest"}
    if task == "tiger":
        adapter.source_mode = True
        adapter.mode = "fixed_checkpoint"
    context = adapter.agent_context(scenario)
    monitor, formal = context["training_monitor"], context["formal_evaluation"]
    assert monitor["identity"] == "training_inner_holdout"
    assert monitor["distinct_from_formal"] is True
    assert monitor_source in monitor["source"]
    assert formal_source in formal["source"]
    assert formal["identity"] == "formal_validation"
    assert formal["protocol_id"] == scenario.protocol_id
    assert formal["data_sha256"] == "frozen-dataset"
    assert formal["sample_manifest"] == "frozen-row-manifest"
    assert context["preset_role"] == "optional_hints_not_source_research_limits"
    if task != "tiger":
        assert context["configuration_hints"] == adapter.spec.SETTINGS
        assert "allowed_settings" not in context
    if task == "hstu":
        assert "--max-users" in monitor["population_limit"]
        assert "not a subset score from formal validation" in monitor["population_limit"]
    if task == "onetrans":
        assert "first 204800" in formal["population"]


def test_legacy_parameter_only_context_keeps_its_actual_allowed_settings(tmp_path):
    adapter = get_adapter("hstu")
    scenario = ScenarioSpec(adapter="hstu", repository=tmp_path)
    assert adapter.agent_context(scenario)["allowed_settings"] == adapter.spec.SETTINGS


@pytest.mark.parametrize("mode,usage", [("fixed_checkpoint", "Optional calibrate.py"), ("retrain", "retraining/checkpoint selection")])
def test_tiger_context_describes_monitor_use_for_its_actual_training_mode(tmp_path, mode, usage):
    adapter = get_adapter("tiger")
    scenario = ScenarioSpec(adapter="tiger", repository=tmp_path, source_mode="source", training_mode=mode)
    adapter.source_mode, adapter.mode, adapter.manifest = True, mode, {}
    context = adapter.agent_context(scenario)
    assert usage in context["training_monitor"]["usage"]
    assert ("training_launcher" in context) is (mode == "retrain")
    if mode == "retrain":
        assert "explicit execution step/epoch limit" in context["formal_training"]
