"""Budget cutoffs preserve a trainer's real checkpoint and scoring lifecycle."""

import json
import os
import shutil
import subprocess

import pytest

from openrse.tasks.autorse.execution import validate_execution_receipt
from openrse.tasks.autorse.execution_source import prepare_execution
from openrse.tasks.autorse.execution_support import TrainingBudget
from test_execution_budget import ROOT, torch_python


def exhausted_budget():
    budget = TrainingBudget({"sha256": "finalize", "execution": {"max_optimizer_steps": 2}}, "new_repo")
    for _ in budget.batches(range(7)):
        budget.calls += 1
    return budget


def test_native_finalizer_is_once_only_and_cannot_add_training_updates():
    budget = exhausted_budget()
    calls = []
    first = budget.finalize(lambda: calls.append("evaluated-and-saved"))
    assert budget.finalize(lambda: calls.append("duplicate")) == first
    assert calls == ["evaluated-and-saved"]
    assert first["status"] == "completed" and first["reason"] == "max_optimizer_steps"
    assert budget.summary()["optimizer_steps"] == budget.summary()["optimizer_step_calls"] == 2

    invalid = exhausted_budget()
    def update_during_finalize():
        invalid.calls += 1
    with pytest.raises(ValueError, match="must not perform optimizer updates"):
        invalid.finalize(update_during_finalize)
    assert invalid.summary()["finalizations"][0]["status"] == "failed"
    with pytest.raises(ValueError, match="bypassed"):
        validate_execution_receipt(invalid.request, invalid.summary())


def test_unbounded_or_untrained_finalizer_is_noop_and_native_failure_propagates():
    for spec in ({}, {"max_optimizer_steps": 2}):
        budget = TrainingBudget({"execution": spec}, "new_repo")
        assert budget.finalize(lambda: pytest.fail("No reached training boundary")) is None
    failed = exhausted_budget()
    def cannot_save():
        raise OSError("checkpoint write failed")
    with pytest.raises(OSError, match="checkpoint write failed"):
        failed.finalize(cannot_save)
    assert failed.summary()["finalizations"][0]["status"] == "failed"


def test_epoch_exhaustion_requires_the_epoch_body_to_complete():
    budget = TrainingBudget({"execution": {"max_epochs": 1}}, "new_repo")
    for _ in budget.epochs(range(4)):
        assert budget.exhaustion_reason() is None
        for _ in budget.batches(range(3)):
            budget.calls += 1
        assert budget.exhaustion_reason() is None
    assert budget.exhaustion_reason() == "max_epochs"
    receipt = budget.finalize(lambda: None)
    assert receipt["stage_optimizer_steps"] == 3 and receipt["status"] == "completed"


@pytest.mark.parametrize("step_limit,epochs,expected_steps,expected_evals,finalization_status", [
    (20, 2, 20, [20], "completed"),
    (134, 2, 134, [134], "native_completed"),
    (None, 2, 268, [134, 268], None),
])
def test_real_wukong_cpu_short_training_finalizes_reload_and_scores(
        tmp_path, step_limit, epochs, expected_steps, expected_evals, finalization_status):
    upstream = ROOT / "vendor/AutoRSE/benchmark/tasks/wukong_task/environment/baseline/fuxictr"
    if not upstream.is_dir():
        pytest.skip("Pinned WuKong checkout is needed for the CPU integration")
    source = tmp_path / "source"
    shutil.copytree(upstream, source / "fuxictr")
    prepare_execution("wukong", source)
    script = source / "train.py"
    script.write_text('''import json
from collections import OrderedDict
from pathlib import Path
import sys
import torch
import numpy as np

torch.set_num_threads(1)
torch.manual_seed(2024)
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "fuxictr"), str(root / "fuxictr/model_zoo/WuKong")]
from fuxictr.features import FeatureMap
from src import WuKong

feature_map = FeatureMap("tiny", str(root))
feature_map.features = OrderedDict((name, {"type": "categorical", "source": "", "vocab_size": 8})
                                   for name in ("user_id", "item_id"))
feature_map.num_fields = 2
feature_map.total_features = 16
feature_map.labels = ["label"]
feature_map.set_column_index()
params = dict(model_root=str(root / "models"), model_id="tiny", gpu=-1, verbose=0,
              metrics=["AUC", "logloss"], monitor="AUC", monitor_mode="max",
              early_stop_patience=100, reduce_lr_on_plateau=False, optimizer="Adam",
              loss="binary_crossentropy", learning_rate=.002, embedding_dim=4,
              num_wukong_layers=1, lcb_features=2, fmb_features=2, fmb_mlp_units=[4],
              fmp_rank_k=2, mlp_hidden_units=[4], mlp_batch_norm=False, net_dropout=0.)
class ObservedWuKong(WuKong):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_at = []
    def eval_step(self):
        self.eval_at.append(self._total_steps)
        return super().eval_step()

model = ObservedWuKong(feature_map, **params)
Path(model.checkpoint).parent.mkdir(parents=True, exist_ok=True)
batch = {"user_id": torch.tensor([1, 2, 3, 4, 1, 2, 3, 4]),
         "item_id": torch.tensor([1, 2, 1, 2, 3, 4, 3, 4]),
         "label": torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.])}
model.fit([batch] * 134, validation_data=[batch], epochs=int(sys.argv[1]))
predictions = model.predict([batch])
metrics = model.evaluate([batch])
reloaded = WuKong(feature_map, **params)
reloaded.load_weights(model.checkpoint)
assert np.array_equal(predictions, reloaded.predict([batch]))
assert np.isfinite(predictions).all() and len(predictions) == 8
assert all(np.isfinite(v) for v in metrics.values())
Path("result.json").write_text(json.dumps({"steps": model._total_steps,
    "eval_at": model.eval_at, "checkpoint_size": Path(model.checkpoint).stat().st_size,
    "predictions": predictions.tolist(), "metrics": metrics}))
''', encoding="utf-8")
    execution = {} if step_limit is None else {"max_optimizer_steps": step_limit}
    request = {"sha256": "wukong-cpu-finalize", "execution": {"initialization": "fresh", **execution}}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENRSE_STAGE": "train", "OPENRSE_LINES": "{}",
           "OPENRSE_EXECUTION": json.dumps(request), "OPENRSE_EXECUTION_TASK": "wukong"}
    receipt = tmp_path / "loaded.json"
    process = subprocess.run([str(torch_python()), str(ROOT / "src/openrse/tasks/autorse/loaded.py"),
                              str(source), str(receipt), str(script), str(epochs)], cwd=tmp_path,
                             env=env, capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stderr
    result = json.loads((tmp_path / "result.json").read_text())
    recorded = json.loads(receipt.read_text())
    assert result["steps"] == recorded["optimizer_steps"] == expected_steps
    assert recorded["optimizer_step_calls"] == expected_steps
    assert recorded["parameter_update_observed"]
    assert result["eval_at"] == expected_evals
    assert result["checkpoint_size"] > 0 and len(result["predictions"]) == 8
    finalizations = recorded["execution"]["finalizations"]
    assert [r["status"] for r in finalizations] == ([finalization_status] if finalization_status else [])
    validate_execution_receipt(request, recorded["execution"])
