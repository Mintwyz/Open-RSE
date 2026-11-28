"""A task subprocess must use the current trial's files and execution mode."""

import os
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from openrse.tasks.onetrans import worker as onetrans
from openrse.tasks.rankmixer import worker as rankmixer
from openrse.tasks.wukong import worker as wukong


def test_wukong_training_uses_private_scratch(tmp_path, monkeypatch):
    base, out = tmp_path / "baseline", tmp_path / "artifacts"
    base.mkdir()
    out.mkdir()
    monkeypatch.setenv("WUKONG_SCRATCH", str(tmp_path / "shared"))
    monkeypatch.setenv("WUKONG_REUSE_SCRATCH", "1")
    (base / "train.py").write_text(
        dedent(
            """\
        import os
        from pathlib import Path

        def upstream_patch_points():
            dataset_dir = DATASETS_ROOT / dataset / "input"
            training_seconds = time.perf_counter() - start
            scores = model.predict(test_gen)

        assert "WUKONG_SCRATCH" not in os.environ
        assert "WUKONG_REUSE_SCRATCH" not in os.environ
        result = Path.cwd() / "datasets/movielenslatest/experiments/openrse"
        (result / "preprocessing").mkdir(parents=True)
        (result / "checkpoint.pt").write_bytes(b"fixture")
        Path("steps").write_text("8")
    """
        )
    )
    measurements = wukong.train(base, tmp_path, out, {"learning_rate": 0.001}, "formal")
    assert measurements == {"steps": 8} and (out / "checkpoint.pt").is_file()
    assert os.environ["WUKONG_REUSE_SCRATCH"] == "1"


def test_onetrans_training_ignores_outer_distributed_launcher(tmp_path, monkeypatch):
    base, out = tmp_path / "baseline", tmp_path / "artifacts"
    (base / "scripts").mkdir(parents=True)
    out.mkdir()
    existing = str(tmp_path / "other")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("PYTHONPATH", existing)
    (base / "scripts/train_kuaisar.py").write_text(
        dedent(
            """\
        import os
        from pathlib import Path

        assert "LOCAL_RANK" not in os.environ
        assert Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) == Path(__file__).parents[1]
        result = Path.cwd() / "output"
        result.mkdir()
        (result / "best.pt").write_bytes(b"fixture")
    """
        )
    )
    onetrans.train(base, tmp_path, out, {"learning_rate": 0.001}, "formal")
    assert (out / "checkpoint.pt").read_bytes() == b"fixture"
    assert os.environ["LOCAL_RANK"] == "3" and os.environ["PYTHONPATH"] == existing


@pytest.mark.parametrize(("platform", "expected_workers"), [("win32", 0), ("linux", 4)])
def test_rankmixer_memmap_loader_and_column_labels(
    tmp_path, monkeypatch, platform, expected_workers
):
    base, out = tmp_path / "baseline", tmp_path / "artifacts"
    base.mkdir()
    out.mkdir()
    (base / "config.yaml").write_text("num_workers: 4\n")
    monkeypatch.setattr(rankmixer, "sys", SimpleNamespace(platform=platform))

    def train_fixture(script, args, cwd):
        config = yaml.safe_load(Path(args[args.index("--config") + 1]).read_text())
        assert config["num_workers"] == expected_workers and config["lr_dense"] == 0.001
        (cwd / "output").mkdir()
        (cwd / "output/checkpoint.pt").write_bytes(b"fixture")

    monkeypatch.setattr(rankmixer.runtime, "program", train_fixture)
    rankmixer.train(base, tmp_path, out, {"lr_dense": 0.001}, "formal")
    (tmp_path / "val").mkdir()
    labels = np.array([[0], [1]])
    scores = np.array([0.1, 0.9])
    np.save(tmp_path / "val/labels.npy", labels)

    def load_validation(*, num_workers):
        assert num_workers == expected_workers

    def evaluate_fixture(checkpoint, data, split):
        upstream.build_dataloader(num_workers=4)
        upstream.roc_auc_score(labels, scores)

    upstream = SimpleNamespace(build_dataloader=load_validation, evaluate=evaluate_fixture)
    monkeypatch.setitem(sys.modules, "evaluate", upstream)
    monkeypatch.setitem(
        sys.modules, "sklearn.metrics", SimpleNamespace(roc_auc_score=lambda *args: 1.0)
    )
    predictions, truth = rankmixer.evaluate(base, tmp_path, out, {})
    assert np.array_equal(predictions["scores"], scores)
    assert np.array_equal(truth["labels"], labels[:, 0])
