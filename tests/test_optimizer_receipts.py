"""Observed optimizer settings come from a successful real update, not config defaults."""
import json
import os
import subprocess

import pytest

from test_execution_budget import ROOT, torch_python


@pytest.mark.parametrize("failed_step", [False, True])
def test_first_optimizer_step_records_effective_lr_only_after_success(tmp_path, failed_step):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.json").write_text('{"learning_rate": 0.001}', encoding="utf-8")
    script = source / "train.py"
    script.write_text('''import argparse, gc, json, torch, weakref
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--learning-rate', type=float, default=.001)
p.add_argument('--fail', action='store_true')
args=p.parse_args()
cfg=json.loads(Path(__file__).with_name('model.json').read_text())
assert cfg['learning_rate']==.001
w=torch.nn.Parameter(torch.tensor(1.0))
optimizer=torch.optim.SGD([w], lr=args.learning_rate)
if args.fail:
    def reject(*args, **kwargs): raise RuntimeError('Expected rejected update')
    optimizer.register_step_pre_hook(reject)
(w*w).backward()
optimizer.step()
reference=weakref.ref(optimizer)
del optimizer
gc.collect()
assert reference() is None, 'Telemetry must not retain optimizer state between training stages'
Path('updated.json').write_text(json.dumps(float(w.detach())))
''', encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key not in {"OPENRSE_EXECUTION", "OPENRSE_SAMPLING_TASK"}}
    env.update(OPENRSE_STAGE="train", OPENRSE_LINES="{}", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    receipt = tmp_path / "loaded.json"
    process = subprocess.run([str(torch_python()), str(ROOT / "src/openrse/tasks/autorse/loaded.py"),
        str(source), str(receipt), str(script), "--learning-rate", "0.002", *(["--fail"] if failed_step else [])],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    if failed_step:
        assert process.returncode != 0 and recorded["optimizer_first_steps"] == []
        assert recorded["optimizer_steps"] == 0
    else:
        assert process.returncode == 0, process.stderr
        assert json.loads((tmp_path / "updated.json").read_text()) == pytest.approx(.996)
        assert recorded["optimizer_first_steps"] == [{"optimizer_class": "torch.optim.sgd.SGD",
            "optimizer_step_call": 1, "param_groups": [{"group": 0, "lr": .002}]}]
