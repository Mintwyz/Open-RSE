"""Exercise the actual local TIGER child without Torch, Docker or external data."""

import json

from openrse.tasks.tiger.source_protocol import launch_child


def test_local_calibration_reads_staged_paths_in_task_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENRSE_EXECUTOR", "local")
    monkeypatch.setenv("TIGER_CALIBRATION_FILE", "stale.json")
    private = tmp_path / "本机 task"
    source = tmp_path / "source"
    view = private / "input"
    scratch = private / "output"
    source.mkdir()
    view.mkdir(parents=True)
    scratch.mkdir()
    (view / "inner.txt").write_text("holdout")
    (private / "fixed.pt").write_bytes(b"checkpoint")
    (source / "calibrate.py").write_text(
        "import os\n"
        "def calibrate(input_dir, checkpoint, seed):\n"
        "    assert 'TIGER_CALIBRATION_FILE' not in os.environ\n"
        "    assert checkpoint.read_bytes() == b'checkpoint'\n"
        "    return {'data': (input_dir / 'inner.txt').read_text(), 'seed': seed}\n"
    )
    launch_child("calibrate", source, view, scratch, {
        "seed": 2024, "changed_lines": {"calibrate.py": [2]}, "input": "/data/input", "checkpoint": "/fixed.pt",
    })
    assert json.loads((scratch / "calibration.json").read_text()) == {"data": "holdout", "seed": 2024}
    assert "calibrate.py" in json.loads((scratch / "loaded.json").read_text())["loaded"]
