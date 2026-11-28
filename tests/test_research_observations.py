import hashlib
import json
import sys
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from openrse.contracts import ArtifactBundle, BehaviorCheck, ExecutionAttempt, ExperimentResult, ResearchContext, ScenarioSpec
from openrse.execution.checks import observe, validate_observers, verify_observations
from openrse.runtime import isolation
from openrse.tasks import get_adapter
from openrse.tasks.autorse.settings import validate_settings
from test_execution_methods import plan
from openrse.contracts import AppConfig


@pytest.mark.parametrize("action", [
    {"editable_file": "model.json", "patch": {"op": "replace", "path": "/num_blocks", "value": 3}},
    {"file": "model.json", "set": {"num_blocks": 3}},
    {"path": "model.json", "set": {"num_blocks": 3}},
])
def test_hstu_archived_plans_validate_only_the_actual_replacement(tmp_path, action):
    adapter = get_adapter("hstu")
    parent, candidate = tmp_path / "parent", tmp_path / "candidate"
    for root in (parent, candidate):
        root.mkdir()
        (root / "model.json").write_text('{"num_blocks":4}')
    adapter.scenario = ScenarioSpec(repository=parent, source_mode="source")
    proposal = plan(AppConfig(scenario=adapter.scenario))
    proposal.proposal.action = proposal.details.changes = action
    ctx = SimpleNamespace(champion=SimpleNamespace(artifacts=ArtifactBundle(workspace=parent)))
    request = SimpleNamespace(plan=proposal, workspace=candidate, ctx=ctx)
    with pytest.raises(ValueError, match="identical"):
        adapter.verify_intent(request)
    (candidate / "model.json").write_text('{"num_blocks":3}')
    assert adapter.verify_intent(request).values == {"num_blocks": 3}
    (candidate / "model.json").write_text('{"num_blocks":2}')
    with pytest.raises(ValueError, match="selected action"):
        adapter.verify_intent(request)


def test_source_can_extend_configuration_while_finite_search_retains_its_actions():
    presets = {"num_blocks": (4, 3, 2)}
    source = {"num_blocks": 5, "time_basis": {"learnable": True}}
    assert validate_settings("hstu", presets, source, source=True) == source
    with pytest.raises(ValueError):
        validate_settings("hstu", presets, source)
    with pytest.raises(ValueError):
        validate_settings("hstu", presets, {"num_blocks": True}, source=True)


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_observation_freezes_real_inputs_and_excludes_labels(tmp_path, monkeypatch, executor):
    script = tmp_path / "target.py"
    script.write_text("""
import json, os, sys
from pathlib import Path
packet = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for field in ("candidate_artifacts", "parent_artifacts"):
    assert {p.name for p in Path(packet[field]).iterdir()} == {"checkpoint.pt", "validation.npz"}
assert "OPENRSE_API_KEY" not in os.environ
assert Path(packet["candidate_source"]).is_dir()
print(json.dumps({"passed": True, "summary": "observed", "observations": {"calls": 4}}))
""", encoding="utf-8")
    check = BehaviorCheck(name="target", script=script, sha256=hashlib.sha256(script.read_bytes()).hexdigest())
    root = tmp_path / "parent"
    source = root / "workspace"
    source.mkdir(parents=True)
    for directory in [root, tmp_path / "attempt"]:
        artifacts = directory / "artifacts"
        artifacts.mkdir(parents=True)
        for name in ["truth.npz", "validation.npz", "checkpoint.pt", "protocol.json"]:
            (artifacts / name).write_bytes(b"artifact")
    scenario = ScenarioSpec(repository=source, source_mode="source", executor=executor, python=sys.executable,
                            goal="Change observed operation",
                            behavior_checks=[check])
    parent = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
                              protocol_id=scenario.protocol_id, artifacts=ArtifactBundle(workspace=source))
    ctx = ResearchContext(scenario=scenario, run_dir=tmp_path, round_id="001", champion=parent)
    proposal = plan(AppConfig(scenario=scenario))
    location = tmp_path / "attempt"
    (location / "workspace").mkdir()
    measurement = {"candidate": "a", "parent": "b", "metrics": {"mse": 2}}
    def isolated(argv, mounts, **kwargs):
        assert executor == "docker"
        guests = {mount.guest for mount in mounts}
        assert all(not mount.writable for mount in mounts)
        assert {"/artifacts/validation.npz", "/parent-artifacts/checkpoint.pt", "/candidate", "/parent"} <= guests
        assert not any("truth" in entry or "protocol.json" in entry for entry in guests)
        return CompletedProcess(argv, 0, json.dumps({"passed": True, "summary": "observed", "observations": {"calls": 4}}))
    monkeypatch.setattr(isolation, "run_isolated", isolated)
    validate_observers(scenario)
    receipts = observe(ctx, proposal, 1, location, measurement, source, None)
    attempt = ExecutionAttempt(number=1, workspace=location / "workspace", stage="evaluate",
                               code_version="a", outcome="measured", evidence={"behavior_checks": receipts})
    verify_observations(scenario, attempt, proposal, measurement)
    with pytest.raises(ValueError, match="frozen experiment"):
        verify_observations(scenario, attempt, proposal, {**measurement, "candidate": "different"})
    if executor == "local":
        monkeypatch.setattr("openrse.runtime.environment.run_local_observer",
                            lambda *a, **kw: CompletedProcess([], 0, '{"passed":true}'))
    else:
        monkeypatch.setattr(isolation, "run_isolated", lambda *a, **kw: CompletedProcess([], 0, '{"passed":true}'))
    with pytest.raises(ValueError, match="invalid observations"):
        observe(ctx, proposal, 2, location, measurement, source, None)
    script.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned"):
        validate_observers(scenario)
