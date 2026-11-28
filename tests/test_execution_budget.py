"""Execution limits must reach a real CPU training loop and a sealed receipt."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.contracts import ExecutionSpec, ScenarioSpec
from openrse.tasks.autorse.execution import execution_protocol_id, resolve_execution, validate_execution_receipt
from openrse.tasks.autorse.execution_source import prepare_execution
from openrse.tasks.autorse.execution_support import TrainingBudget, launch_arguments


ROOT = Path(__file__).resolve().parents[1]


def test_formal_execution_changes_protocol_and_probe_does_not():
    base = "protocol/full"
    assert execution_protocol_id(base, ExecutionSpec()) == base
    assert execution_protocol_id(base, ExecutionSpec(initialization="fresh", timeout_seconds=10)) == base
    bounded = execution_protocol_id(base, ExecutionSpec(max_optimizer_steps=200, training_user_limit=2048))
    assert bounded != base
    assert execution_protocol_id(bounded, ExecutionSpec(max_optimizer_steps=200, training_user_limit=2048)) == bounded
    assert execution_protocol_id(base, ExecutionSpec(max_optimizer_steps=20, training_user_limit=2048)) != bounded


def test_legacy_empty_execution_survives_configuration_round_trip(tmp_path, monkeypatch):
    from openrse.tasks import get_adapter
    (tmp_path / "model.json").write_text('{"num_blocks": 4}')
    original = ScenarioSpec(repository=tmp_path, adapter="hstu", source_mode="legacy")
    scenario = ScenarioSpec.model_validate(original.model_dump(mode="json"))
    execution = ExecutionSpec.model_validate(ExecutionSpec().model_dump(mode="json"))
    plan = SimpleNamespace(kind="formal", details=SimpleNamespace(execution=execution))
    adapter = get_adapter("hstu")
    adapter.scenario = scenario
    monkeypatch.setattr(adapter, "command", lambda *args: "legacy-command")
    assert adapter.training_command(scenario, plan, tmp_path, tmp_path / "out") == "legacy-command"
    assert not (tmp_path / "out").exists()
    plan.details.execution = ExecutionSpec(max_optimizer_steps=3)
    with pytest.raises(ValueError, match="require source_mode"):
        adapter.training_command(scenario, plan, tmp_path, tmp_path / "out")


@pytest.mark.parametrize("spec", [None, {}, {"timeout_seconds": 60}, {"parameters": {"lr": 0.01}},
                                  {"initialization": "fresh"}, {"training_user_limit": 2048}])
def test_tiger_without_step_or_epoch_limit_keeps_exact_pinned_epochs(spec):
    from openrse.tasks.tiger.source_protocol import validate_training_epochs
    request = {"execution": spec} if spec is not None else None
    records = [{"epoch": 0, "train_loss": .5}, {"epoch": 1, "train_loss": .4}]
    validate_training_epochs(records, 2, request)
    for invalid in (records[:1], records + [{"epoch": 2, "train_loss": .3}]):
        with pytest.raises(ValueError, match="pinned schedule"):
            validate_training_epochs(invalid, 2, request)


@pytest.mark.parametrize("spec", [{"max_optimizer_steps": 3}, {"max_epochs": 1}])
def test_tiger_explicit_training_limit_allows_bounded_epoch_prefix(spec):
    from openrse.tasks.tiger.source_protocol import validate_training_epochs
    validate_training_epochs([{"epoch": 0, "train_loss": .5}], 2, {"execution": spec})
    with pytest.raises(ValueError, match="pinned schedule"):
        validate_training_epochs([{"epoch": 1, "train_loss": .5}], 2, {"execution": spec})


@pytest.mark.parametrize("adapter,expected", [("hstu", {"max_optimizer_steps": 20}), ("tiger", {"max_evaluation_users": 256})])
def test_probe_defaults_survive_configuration_archive(tmp_path, adapter, expected):
    scenario = ScenarioSpec(repository=tmp_path, adapter=adapter)
    plan = SimpleNamespace(kind="probe", details=SimpleNamespace(execution=ExecutionSpec()))
    first = resolve_execution(scenario, plan, tmp_path, tmp_path / "first")
    archived = ScenarioSpec.model_validate(scenario.model_dump(mode="json"))
    restored = resolve_execution(archived, plan, tmp_path, tmp_path / "restored")
    assert first == restored
    assert all(first["execution"][key] == value for key, value in expected.items())
    if adapter == "tiger":
        assert first["execution"]["initialization"] == "pretrained"
        assert "max_optimizer_steps" not in first["execution"]


def test_fixed_checkpoint_rejects_explicit_training_probe(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="tiger", probe_execution=ExecutionSpec(max_optimizer_steps=20))
    plan = SimpleNamespace(kind="probe", details=SimpleNamespace(execution=ExecutionSpec()))
    with pytest.raises(ValueError, match="does not train"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "probe")


def test_fixed_probe_plan_cannot_exceed_evaluation_user_budget(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, adapter="tiger")
    plan = SimpleNamespace(kind="probe", details=SimpleNamespace(execution=ExecutionSpec(max_evaluation_users=5000)))
    with pytest.raises(ValueError, match="max_evaluation_users exceeds"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "probe")


@pytest.mark.parametrize("epochs", [None, {}, {"train": 4}, {"train": 0}, {"train": "2"}])
def test_epoch_budget_requires_actual_bounded_observation(epochs):
    request = {"sha256": "epoch-request", "execution": {"max_epochs": 3, "initialization": "fresh"}}
    recorded = {"request_sha256": "epoch-request", "optimizer_steps": 2, "initialization": "fresh", "stage_epochs": epochs}
    with pytest.raises(ValueError, match="epoch"):
        validate_execution_receipt(request, recorded)


def test_bounded_hstu_preparation_preview_and_inspection_share_protocol(tmp_path, monkeypatch):
    from test_autorse_preparation import mock_upstream
    from openrse.config import preview_definition
    from openrse.tasks import get_adapter
    from openrse.tasks.autorse.prepare import load_task_template, prepare_settings_task, validate_prepare_request
    from openrse.tasks.autorse.specs import SPECS
    env, _, _ = mock_upstream(tmp_path, monkeypatch, "hstu")
    config = load_task_template(tmp_path, "hstu")
    config.scenario.execution = ExecutionSpec(max_optimizer_steps=200, training_user_limit=2048)
    requested = config.model_copy(deep=True)
    resolved = prepare_settings_task(tmp_path, env, Path(sys.executable), None, SPECS["hstu"], config=config)
    manifest = json.loads(resolved.scenario.task_manifest.read_text())
    expected = execution_protocol_id(manifest["protocol_id"], requested.scenario.execution)
    assert resolved.scenario.protocol_id == expected != manifest["protocol_id"]
    assert get_adapter("hstu").inspect(resolved.scenario)["ready"]
    assert preview_definition(requested)["protocol_id"] == expected
    assert validate_prepare_request(tmp_path, "hstu", resolved.scenario) is False
    stale = resolved.scenario.model_copy(update={"protocol_id": manifest["protocol_id"]})
    with pytest.raises(ValueError, match="Unexpected HSTU"):
        validate_prepare_request(tmp_path, "hstu", stale)


@pytest.mark.parametrize("task,entry", [("hstu", "train.py"), ("rankmixer", "train.py"),
    ("intsr", "utils/Runner.py"), ("wukong", "fuxictr/fuxictr/pytorch/models/rank_model.py"),
    ("onetrans", "scripts/train_kuaisar.py")])
def test_pinned_five_training_entries_accept_budget_instrumentation(tmp_path, task, entry):
    upstream = ROOT / f"vendor/AutoRSE/benchmark/tasks/{task}_task/environment/baseline" / entry
    if not upstream.is_file():
        pytest.skip("Pinned source is not installed")
    destination = tmp_path / entry
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(upstream.read_bytes())
    prepare_execution(task, tmp_path)
    text = destination.read_text(encoding="utf-8")
    assert "execution_support" in text
    compile(text, str(destination), "exec")
    if task == "rankmixer":
        import ast
        tree = ast.parse(text)
        evaluation = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
        assert "execution_support" not in ast.unparse(evaluation)


def test_plan_consumes_defaults_and_cannot_change_population(tmp_path):
    scenario = ScenarioSpec(repository=tmp_path, execution=ExecutionSpec(max_optimizer_steps=200, training_user_limit=2048),
                            probe_execution=ExecutionSpec(max_optimizer_steps=20))
    plan = SimpleNamespace(kind="formal", details=SimpleNamespace(execution=ExecutionSpec()))
    formal = resolve_execution(scenario, plan, tmp_path, tmp_path / "formal")
    assert formal["execution"]["max_optimizer_steps"] == 200
    plan.kind = "probe"
    probe = resolve_execution(scenario, plan, tmp_path, tmp_path / "probe")
    assert probe["execution"]["max_optimizer_steps"] == 20
    assert probe["execution"]["training_user_limit"] == 2048
    plan.details.execution = ExecutionSpec(training_user_limit=1024)
    with pytest.raises(ValueError, match="fixed task control"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "invalid")
    plan.details.execution = ExecutionSpec(max_optimizer_steps=21)
    with pytest.raises(ValueError, match="configured limit"):
        resolve_execution(scenario, plan, tmp_path, tmp_path / "invalid")


def test_hstu_population_receipt_uses_actual_dataset_ids():
    request = {"sha256": "a", "execution": {"training_user_limit": 2, "initialization": "fresh"}}
    budget = TrainingBudget(request, "hstu")
    dataset = SimpleNamespace(store=SimpleNamespace(user_ids=np.array([9, 3, 7])))
    budget.observe_users(SimpleNamespace(dataset=dataset, indices=[0, 1]))
    first = budget.summary()
    assert first["training_user_count"] == 2 and len(first["training_users_sha256"]) == 64
    with pytest.raises(ValueError, match="fixed prefix"):
        budget.observe_users(SimpleNamespace(dataset=dataset, indices=[1, 2]))


def test_launch_parameters_are_consumed_or_rejected(tmp_path, monkeypatch):
    script = tmp_path / "train.py"
    script.write_text("parser.add_argument('--lr', type=float)\nparser.add_argument('--seed', type=int)\n")
    monkeypatch.setenv("OPENRSE_CANDIDATE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENRSE_EXECUTION_TASK", "hstu")
    spec = {"parameters": {"lr": 0.02}, "max_epochs": 3, "training_user_limit": 2048}
    monkeypatch.setenv("OPENRSE_EXECUTION", json.dumps({"execution": spec}))
    _, args = launch_arguments(script, ["--lr", .1])
    assert args == ["--lr", "0.02", "--epochs", "3", "--max-users", "2048"]
    for key in ("unknown", "seed"):
        spec["parameters"] = {key: 1}
        monkeypatch.setenv("OPENRSE_EXECUTION", json.dumps({"execution": spec}))
        with pytest.raises(ValueError, match="no declared CLI" if key == "unknown" else "protocol-owned"):
            launch_arguments(script, [])


def torch_python():
    if importlib.util.find_spec("torch"):
        return Path(sys.executable)
    configured = os.environ.get("OPENRSE_TEST_TORCH_PYTHON")
    candidate = Path(configured) if configured else ROOT / ".venv-gpu/Scripts/python.exe"
    if candidate.is_file():
        return candidate
    pytest.skip("CPU integration needs a Python environment with PyTorch")


@pytest.mark.parametrize("task,optimizers", [("hstu", 1), ("rankmixer", 2)])
def test_real_cpu_training_stops_after_complete_update_cycles(tmp_path, task, optimizers):
    source = tmp_path / "source"
    source.mkdir()
    target = "item_ids, timestamps, targets" if task == "hstu" else "step, (x_num, x_cat, labels)"
    iterable = "[(0, 0, 0)] * 9" if task == "hstu" else "enumerate([(0, 0, 0)] * 9)"
    script = source / "train.py"
    script.write_text(f'''import torch
from pathlib import Path
p = torch.nn.Parameter(torch.tensor(1.0, device='cpu'))
q = torch.nn.Parameter(torch.tensor(1.0, device='cpu'))
a = torch.optim.SGD([p], lr=.1)
b = torch.optim.SGD([q], lr=.1)
for epoch in range(10):
    for {target} in {iterable}:
        a.zero_grad()
        (p * p).backward()
        a.step()
        if {optimizers} == 2:
            b.zero_grad()
            (q * q).backward()
            b.step()
    Path('checkpoint.txt').write_text(str(float(p.detach())))
''')
    prepare_execution(task, source)
    request = {"sha256": "cpu-test", "execution": {"max_optimizer_steps": 3, "max_epochs": 10, "initialization": "fresh"}}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENRSE_STAGE": "train", "OPENRSE_LINES": "{}",
           "OPENRSE_EXECUTION": json.dumps(request), "OPENRSE_EXECUTION_TASK": task}
    receipt = tmp_path / "loaded.json"
    process = subprocess.run([str(torch_python()), str(ROOT / "src/openrse/tasks/autorse/loaded.py"),
                              str(source), str(receipt), str(script)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stderr
    recorded = json.loads(receipt.read_text())
    assert recorded["optimizer_steps"] == 3
    assert recorded["optimizer_step_calls"] == 3 * optimizers
    assert len(recorded["optimizer_first_steps"]) == optimizers
    assert all(item["param_groups"] == [{"group": 0, "lr": .1}]
               for item in recorded["optimizer_first_steps"])
    assert float((tmp_path / "checkpoint.txt").read_text()) == pytest.approx(.512)
    validate_execution_receipt(request, recorded["execution"])


def test_intsr_budget_keeps_both_training_stages():
    budget = TrainingBudget({"execution": {"max_optimizer_steps": 5}}, "intsr")
    for stage in ("rec", "src"):
        for _ in budget.epochs(range(6), stage):
            for _ in budget.batches(range(100), stage):
                budget.calls += 1
    assert budget.stage_steps == {"rec": 2, "src": 3}
    assert budget.steps == 5


def test_intsr_joint_loop_counts_real_updates_and_saves_at_the_cap(tmp_path):
    source = tmp_path / "source"
    script = source / "utils/Runner.py"
    script.parent.mkdir(parents=True)
    script.write_text('''import torch
from pathlib import Path
def tqdm(items): return items
class JointRunner:
    def __init__(self):
        self.epoch = 6
        self.rec_train_loader = range(100)
        self.p = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([self.p], lr=.1)
    def train(self):
        for epoch in range(self.epoch):
            for step, rec_batch in enumerate(tqdm(self.rec_train_loader)):
                self.optimizer.zero_grad()
                (self.p ** 2).backward()
                self.optimizer.step()
            Path('checkpoint.txt').write_text(str(float(self.p.detach())))
JointRunner().train()
''')
    prepare_execution("intsr", source)
    request = {"sha256": "joint", "execution": {"max_optimizer_steps": 3, "initialization": "fresh"}}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENRSE_STAGE": "train", "OPENRSE_LINES": "{}",
           "OPENRSE_EXECUTION": json.dumps(request), "OPENRSE_EXECUTION_TASK": "intsr"}
    receipt = tmp_path / "loaded.json"
    process = subprocess.run([str(torch_python()), str(ROOT / "src/openrse/tasks/autorse/loaded.py"),
                              str(source), str(receipt), str(script)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stderr
    recorded = json.loads(receipt.read_text())
    validate_execution_receipt(request, recorded["execution"])
    assert recorded["execution"]["optimizer_steps"] == 3
    assert recorded["execution"]["stage_epochs"] == {"train": 1}
    assert float((tmp_path / "checkpoint.txt").read_text()) == pytest.approx(.512)


def test_extra_optimizer_calls_outside_budgeted_loop_are_rejected():
    request = {"sha256": "bounded", "execution": {"max_optimizer_steps": 2}}
    budget = TrainingBudget(request, "hstu")
    for _ in budget.batches(range(10)):
        budget.calls += 1
    budget.calls += 1
    with pytest.raises(ValueError, match="bypassed"):
        validate_execution_receipt(request, budget.summary())


def test_tiger_real_cpu_budget_and_fixed_checkpoint_probe(tmp_path, monkeypatch):
    """Run the pinned tiny TIGER on CPU, then score a genuine inference-only probe."""
    from test_tiger_source_execution import tiny_data
    from openrse.tasks.tiger import source_protocol
    from openrse.tasks.tiger.adapter import TigerTaskAdapter
    from openrse.tasks.tiger.protocol import REVISION, file_hash, input_fingerprint, protocol_id
    from openrse.runtime.workspace import copy_workspace, source_digest
    python = str(torch_python())
    upstream = ROOT / "vendor/AutoRSE/benchmark/tasks/tiger_task/environment/baseline"
    if not upstream.is_dir():
        pytest.skip("Pinned TIGER checkout is needed for the CPU integration")
    data = tiny_data(tmp_path)
    baseline = copy_workspace(upstream, tmp_path / "baseline")
    candidate = copy_workspace(baseline, tmp_path / "candidate")
    common = candidate / "common.py"
    common.write_text(common.read_text().replace("config.update(overrides)",
                      "config.update(num_layers=1, num_decoder_layers=1, d_model=16, d_ff=32, num_heads=2, d_kv=4)\n    config.update(overrides)"))
    manifest = {"upstream_revision": REVISION, "epochs": 2, "seed": 2024, "beam": 30,
                "train_batch_size": 2, "inference_batch_size": 2, "input": str(data), "training_mode": "retrain",
                "data_sha256": input_fingerprint(data), "source_sha256": source_digest(baseline)}
    manifest["protocol_id"] = protocol_id(manifest, "retrain")
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(manifest))
    scenario = ScenarioSpec(adapter="tiger", source_mode="source", executor="local", training_mode="retrain",
                            repository=baseline, task_manifest=task_file, python=python,
                            metric="ndcg_at_10", direction="max",
                            execution=ExecutionSpec(max_optimizer_steps=3, max_epochs=5, training_user_limit=2))
    scenario.protocol_id = execution_protocol_id(manifest["protocol_id"], scenario.execution)
    monkeypatch.setattr(sys, "executable", python)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENRSE_EXECUTOR", "local")
    monkeypatch.setenv("OPENRSE_LOCAL_RUNTIME", json.dumps({"python": python, "device": "cpu"}))
    plan = SimpleNamespace(kind="formal", details=SimpleNamespace(execution=ExecutionSpec(), parent_ranking_control=None))
    adapter = TigerTaskAdapter()
    adapter.inspect(scenario)
    out = tmp_path / "training"
    adapter.training_command(scenario, plan, candidate, out)
    request = json.loads((out / "execution.json").read_text())
    for stage in ("stage", "evaluate"):
        source_protocol.run(stage, "retrain", manifest, candidate, out, baseline, "formal", execution=request)
    training = json.loads((out / "protocol.json").read_text())
    assert training["optimizer"]["steps"] == 3
    assert training["optimizer"]["execution"]["training_user_count"] == 2
    assert training["optimizer"]["budget_instrumentation"]["executed_sha256"]
    assert adapter.read_evaluation(out)
    manifest.pop("training_mode")
    manifest.update(checkpoint=str(out / "checkpoint.pt"), checkpoint_sha256=file_hash(out / "checkpoint.pt"))
    manifest["protocol_id"] = f"beauty-full-validation/beam30/top10/{manifest['checkpoint_sha256']}"
    task_file.write_text(json.dumps(manifest))
    scenario.training_mode = "fixed_checkpoint"
    scenario.execution = ExecutionSpec()
    scenario.probe_execution = ExecutionSpec(max_evaluation_users=2)
    scenario.protocol_id = manifest["protocol_id"]
    adapter.inspect(scenario)
    plan.kind = "probe"
    probe = tmp_path / "probe"
    adapter.training_command(scenario, plan, candidate, probe)
    request = json.loads((probe / "execution.json").read_text())
    for stage in ("stage", "evaluate"):
        source_protocol.run(stage, "fixed_checkpoint", manifest, candidate, probe, baseline, "probe", execution=request)
    assert file_hash(probe / "checkpoint.pt") == manifest["checkpoint_sha256"]
    assert adapter.read_evaluation(probe)
    with np.load(probe / "validation.npz") as predictions:
        assert predictions["user_ids"].tolist() == [1, 2]
    assert json.loads((probe / "metrics.json").read_text())["purpose"] == "probe"
