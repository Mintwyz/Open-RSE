"""Exercise real pinned starter loaders on a tiny CPU dataset; no provider or GPU needed."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _digest(numbers):
    import numpy as np
    return hashlib.sha256(np.asarray(numbers, dtype="<i8").tobytes()).hexdigest()


def _cpu_case(task, src, scratch):
    import numpy as np
    import torch
    import polars as pl
    from types import SimpleNamespace
    from torch.utils.data import DataLoader, DistributedSampler

    sys.path.insert(0, str(ROOT / "src"))
    from openrse.tasks.autorse.sampling import TrainingOrder, training_input_path

    sys.path.insert(0, str(src))
    order = TrainingOrder(task, src, training_input_path(src, task))
    order.install()
    try:
        if task == "rankmixer":
            from data.dataset import build_dataloader

            split = scratch / "train"
            split.mkdir()
            rows = np.arange(19)
            np.save(split / "numericals.npy", rows[:, None])
            np.save(split / "categoricals.npy", rows[:, None])
            np.save(split / "labels.npy", rows % 2)
            loader = build_dataloader(scratch, "train", batch_size=4, num_workers=1,
                                      distributed=True, pin_memory=False)
            hashes = []
            for epoch, cut in [(1, 2), (2, 4)]:
                loader.sampler.set_epoch(epoch)
                # An independent sampler gives the expected index sequence.
                control = DistributedSampler(loader.dataset, num_replicas=1, rank=0, seed=2024, drop_last=True)
                control.set_epoch(epoch)
                expected = list(control)[:4 * cut]
                delivered = []
                for i, (features, _, _) in enumerate(loader):
                    delivered.extend(features[:, 0].int().tolist())
                    if i + 1 == cut:
                        break
                rec = order.summary()["epochs"][-1]
                assert delivered == expected and rec["index_sha256"] == _digest(expected)
                assert (rec["delivered_rows"], rec["delivered_batches"], rec["drop_last"]) == (cut * 4, cut, True)
                assert rec["batch_sizes_sha256"] == _digest([4] * cut)
                assert rec["sampler_epoch"] == epoch and rec["sampler_drop_last"] and not rec["exhausted"]
                hashes.append(rec["index_sha256"])
            assert hashes[0] != hashes[1]
        else:
            from scripts import train_kuaisar as starter
            from utils.kuaisar_data import EVENT_FIELDS, SAMPLE_FIELDS

            rows = 11
            pl.DataFrame({k:[1] for k in ("timestamp", *EVENT_FIELDS)}).write_parquet(scratch / "events.parquet")
            table = {k:[0]*rows for k in (*SAMPLE_FIELDS, "history_start", "history_end", "click", "like")}
            table.update(user_id=list(range(rows)), timestamp=list(range(2, rows+2)), click=[i % 2 for i in range(rows)])
            pl.DataFrame(table).write_parquet(scratch / "samples_train.parquet")
            args = SimpleNamespace(batch_size=2, num_workers=0, device="cpu", seq_len=2, seed=2024, max_rows=None)
            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.bias = torch.nn.Parameter(torch.zeros(1))
                    self.rows = []

                def forward(self, non_seq, sequence, seq_mask):
                    self.rows.extend(non_seq[:, 0].tolist())
                    return {"click": self.bias.expand(len(non_seq)), "like": self.bias.expand(len(non_seq))}

            model = Model()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            for shuffle in (False, True):
                torch.manual_seed(2024)
                loader = starter.make_loader(scratch, "train", args, shuffle)
                model.rows.clear()
                starter.run_epoch(model, loader, "cpu", False, torch.float32, 0, 1, 10, 10,
                                  click_only=True, optimizer=optimizer, resume_micro_step=1, max_batches=3)
                rec = order.summary()["epochs"][-1]
                assert rec["training_forward_bound"] and rec["forward_rows"] == 4 and rec["forward_batches"] == 2
                assert rec["forward_index_sha256"] == _digest(model.rows)
                assert rec["delivered_batches"] == 4 and rec["delivered_rows"] == 8
                if shuffle:
                    assert model.rows != [2, 3, 4, 5] and rec["sampler"].endswith("RandomSampler")
                else:
                    assert model.rows == [2, 3, 4, 5] and rec["index_sha256"] == _digest(range(8))
            assert order.summary()["status"] == "observed"
        assert len(order.summary()["epochs"]) == 2
        list(DataLoader(list(range(4)), batch_size=2))
        assert order.summary()["status"] == "partial" and order.summary()["unknown"]
    finally:
        order.close()
    return order.summary()


def test_actual_rankmixer_and_onetrans_training_order(tmp_path):
    import pytest

    python = Path(sys.executable)
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("polars") is None:
        python = ROOT / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            pytest.skip("Task interpreter with torch/polars required for actual starter loader regression")
    for task in ("rankmixer", "onetrans"):
        src = ROOT / f"vendor/AutoRSE/benchmark/tasks/{task}_task/environment/baseline"
        if not src.is_dir():
            pytest.skip("Pinned public starter checkout required")
        scratch = tmp_path / task
        scratch.mkdir()
        result = subprocess.run([str(python), "-B", __file__, task, str(src), str(scratch)],
                                env={**os.environ, "CUDA_VISIBLE_DEVICES":"", "OMP_NUM_THREADS":"1"},
                                timeout=120, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads((scratch / "sampling.json").read_text())["status"] == "partial"


def test_v4_launcher_keeps_traced_candidate_inside_single_rank_and_preserves_v3(monkeypatch, tmp_path):
    from openrse.tasks.autorse import worker

    launches = []
    monkeypatch.setattr(worker.subprocess, "run", lambda argv, **kwargs: launches.append((argv, kwargs)))
    monkeypatch.setenv("OPENRSE_CANDIDATE_ROOT", "/candidate")
    monkeypatch.setenv("OPENRSE_LOAD_RECEIPT", "/trial/loaded.json")
    monkeypatch.setenv("OPENRSE_STAGE", "train")
    monkeypatch.setenv("OPENRSE_SOURCE_PROTOCOL", "autorse-isolated-v4")
    script = tmp_path / "train.py"
    worker.program(script, ["--seed", 2024], tmp_path)
    launched, options = launches.pop()
    assert "torch.distributed.run" in launched and "--nproc-per-node=1" in launched
    assert "--master-addr=127.0.0.1" in launched
    assert Path(launched[-6]).name == "loaded.py" and launched[-3:] == [str(script), "--seed", "2024"]
    assert json.loads(options["env"]["OPENRSE_TRAIN_LAUNCH_ARGV"]) == launched
    assert "PYTHONPATH" not in options["env"]
    monkeypatch.setenv("OPENRSE_SOURCE_PROTOCOL", "autorse-isolated-v3")
    worker.program(script, [], tmp_path)
    assert "torch.distributed.run" not in launches.pop()[0]


def test_unknown_order_cannot_be_promoted_to_observed():
    import pytest
    from openrse.tasks.autorse.sampling import TrainingOrder, validate_training_order

    summary = TrainingOrder("rankmixer", ROOT).summary()
    summary.update(view_sha256="a"*64, source_sha256="b"*64)
    record = {"sampling": summary, "launcher": {"kind":"python", "argv":["python", "train.py"]}}
    validate_training_order(record, "rankmixer", "autorse-isolated-v3", "a"*64, "b"*64)
    summary["status"] = "observed"
    with pytest.raises(ValueError, match="Incomplete training order"):
        validate_training_order(record, "rankmixer", "autorse-isolated-v3", "a"*64, "b"*64)
    with pytest.raises(ValueError, match="view, source or launcher"):
        validate_training_order(record, "rankmixer", "autorse-isolated-v4", "a"*64, "b"*64)


def test_reordered_tensor_does_not_inherit_original_forward_evidence(tmp_path):
    from openrse.tasks.autorse.sampling import training_input_path

    src = ROOT / "vendor/AutoRSE/benchmark/tasks/onetrans_task/environment/baseline"
    name = "scripts/train_kuaisar.py"
    if not (src / name).is_file():
        import pytest
        pytest.skip("Pinned public starter checkout required")
    dest = tmp_path / name
    dest.parent.mkdir()
    code = (src / name).read_text(encoding="utf-8")
    original = training_input_path(src, "onetrans")
    assert original
    dest.write_text(code.replace("output = model(non_seq, sequence, seq_mask)",
                                 "output = model(non_seq.flip(0), sequence, seq_mask)"), encoding="utf-8")
    assert training_input_path(tmp_path, "onetrans") != original
    dest.write_text(code.replace("click_loss = click_loss_fn", "click_loss = 2 * click_loss_fn"), encoding="utf-8")
    assert training_input_path(tmp_path, "onetrans") == original


if __name__ == "__main__":
    name, source, dest = sys.argv[1:]
    (Path(dest) / "sampling.json").write_text(json.dumps(_cpu_case(name, Path(source), Path(dest))))
