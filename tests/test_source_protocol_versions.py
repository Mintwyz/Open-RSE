"""Historical and current launcher protocols can share source content, never run evidence."""

import json
from pathlib import Path
import sys

import pytest

from openrse.config import preview_definition
from openrse.tasks import get_adapter
from openrse.tasks.autorse import platform_source
from openrse.tasks.autorse.prepare import load_task_template, prepare_settings_task, validate_prepare_request
from openrse.tasks.autorse.execution import base_protocol_id
from openrse.tasks.autorse.provenance import file_hash
from openrse.tasks.autorse.specs import SPECS


@pytest.mark.parametrize("task", ["rankmixer", "onetrans"])
def test_portable_old_and_new_launcher_bind_separate_manifests(tmp_path, task):
    cfg = load_task_template(tmp_path, task)
    spec = SPECS[task]
    env = tmp_path / "public"
    (env / "baseline").mkdir(parents=True)
    (env / "baseline/train.py").write_text("pass")
    (env / "requirements.txt").write_text("numpy")
    inputs = env / "datasets" / spec.DATASET / "input"
    inputs.mkdir(parents=True)
    (inputs / "data").write_bytes(b"rows")
    template, = (tmp_path / "configs/tasks").glob("*.yaml")
    original_template = template.read_bytes()

    def prepare(config):
        copy = config.model_copy(deep=True)
        result = prepare_settings_task(tmp_path, env, Path(sys.executable), None, spec, config=copy)
        assert get_adapter(task).inspect(result.scenario)["ready"]
        return result.scenario

    legacy = cfg.model_copy(deep=True)
    legacy.scenario.source_mode = "legacy"
    historical = prepare(legacy)
    assert historical.protocol_id.startswith("autorse-public-v2/")

    old = cfg.model_copy(deep=True)
    old.scenario.protocol_id = historical.protocol_id.replace("autorse-public-v2/", "autorse-isolated-v3/")
    v3 = prepare(old)
    directory = tmp_path / "tasks" / task
    pointer = directory / "current-source.json"
    assert v3.repository.parent.name.startswith("source-v2-")
    assert not pointer.exists()
    v3_data = json.loads(v3.task_manifest.read_bytes())
    # An installed v3 release described the RankMixer entry as evaluate.py:evaluate.
    # Updating display fields on replay would change the archived manifest's identity.
    v3_data["inference_entry"] = "evaluate.py:evaluate"
    v3.task_manifest.write_text(json.dumps(v3_data), encoding="utf-8")
    previous_manifest = v3.task_manifest.read_bytes()
    # A persisted pointer written by a historical installation is still present on upgrade.
    pointer.write_text(json.dumps({"protocol_id": base_protocol_id(v3.protocol_id), "prepared_sha256": v3_data["prepared_sha256"],
                                   "preparation_sha256": file_hash(Path(platform_source.__file__))}))
    assert preview_definition(old)["protocol_id"] == v3.protocol_id
    portable = preview_definition(cfg)
    assert portable["protocol_binding"] == "on_prepare"
    assert portable["source_protocol"] == "autorse-isolated-v4"

    v4 = prepare(cfg)
    assert v4.repository.parent.name == "source-v3-" + v3_data["prepared_sha256"]
    assert v4.protocol_id == v3.protocol_id.replace("autorse-isolated-v3", "autorse-isolated-v4")
    # A shared source pointer identifies preparation; the run additionally binds its training budget.
    assert json.loads(pointer.read_bytes())["protocol_id"] == base_protocol_id(v4.protocol_id)
    default_pointer = pointer.read_bytes()
    for selected, expected in [(old, v3), (cfg, v4)]:
        preview = preview_definition(selected)
        assert preview["protocol_binding"] == "prepared_manifest"
        assert preview["protocol_id"] == expected.protocol_id
        assert Path(preview["repository"]) == expected.repository
        assert Path(preview["task_manifest"]) == expected.task_manifest
        assert prepare(selected).protocol_id == expected.protocol_id
    assert preview_definition(cfg)["training_launcher"] == "torch.distributed.run"
    assert pointer.read_bytes() == default_pointer and v3.task_manifest.read_bytes() == previous_manifest
    assert prepare(legacy).protocol_id == historical.protocol_id
    assert template.read_bytes() == original_template

    wrong_directory = cfg.scenario.model_copy(update={"protocol_id": v4.protocol_id,
                                "repository": v3.repository, "task_manifest": v3.task_manifest})
    with pytest.raises(ValueError, match="outside the prepared task"):
        validate_prepare_request(tmp_path, task, wrong_directory)


def test_other_source_task_rejects_v4(tmp_path):
    cfg = load_task_template(tmp_path, "hstu")
    cfg.scenario.protocol_id = "autorse-isolated-v4/hstu/seed2024/" + "0" * 64 + "/" + "0" * 64
    with pytest.raises(ValueError, match="Unexpected HSTU evaluation protocol"):
        validate_prepare_request(tmp_path, "hstu", cfg.scenario)
