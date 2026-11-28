import json
from hashlib import sha256

import pytest

from openrse.store import RunStore
from openrse.ui.app import workflow
from openrse.ui import timing


def test_workflow_clock_tracks_live_nested_step_across_round_selection(tmp_path):
    directory = tmp_path / "runs" / "hstu"
    with RunStore(directory) as store:
        store.set("status", "running")
        store.set("config", {"scenario": {"adapter": "hstu"}})
        assert workflow(tmp_path, "hstu")["timing"] == {
            "started_at": None, "ended_at": None, "step": None, "training": None,
        }
        store.record_step("002", "select_proposal", "running")
        outer_start = store.events()[0]["timestamp"]
        for _ in range(150):
            store.add_event("note", {})
        scope = {"scope_id": "002:probe-1"}
        store.record_step("002", "run_training", "running", scope)
        step_start = store.events()[-1]["timestamp"]
        log = directory / "rounds/002/experiments/probe-1/task-work/datasets/beauty/working/experiment_log.jsonl"
        log.parent.mkdir(parents=True)
        records = [json.dumps({"epoch": n, "seconds": 99 if n == 0 else 20}) for n in range(6)]
        log.write_text("\n".join(records) + '\n{"epoch":6,', encoding="utf-8")

        data = workflow(tmp_path, "hstu", number=0)
        assert len(data["timeline"]) == 150
        assert data["timing"] == {
            "started_at": outer_start, "ended_at": None,
            "step": {"round_id": "002", "name": "run_training", "started_at": step_start},
            "training": {"completed_epochs": 6, "max_epochs": 50, "eta_seconds": 44 * 20},
        }
        store.record_step("002", "run_training", "success", scope)
        current = workflow(tmp_path, "hstu")["timing"]
        assert current["step"] == {"round_id": "002", "name": "select_proposal", "started_at": outer_start}
        assert current["training"] is None
        store.set("status", "interrupted")
        current = workflow(tmp_path, "hstu")["timing"]
        assert current["ended_at"] == store.events()[-1]["timestamp"]
        assert current["step"] is None and current["training"] is None


def test_epoch_log_only_read_for_matching_experiment_within_run(tmp_path):
    directory = tmp_path / "runs" / "hstu"
    with RunStore(directory) as store:
        store.set("status", "running")
        store.set("config", {"scenario": {"adapter": "hstu"}})
        store.record_step("000", "run_training", "running")
        assert workflow(tmp_path, "hstu")["timing"]["training"] is None
        log = directory / "rounds/000/task-work/datasets/beauty/working/experiment_log.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text('garbled\n{"epoch":49,"seconds":18.5}\n', encoding="utf-8")
        assert workflow(tmp_path, "hstu")["timing"]["training"] == {
            "completed_epochs": 50, "max_epochs": 50, "eta_seconds": 0,
        }
        store.set("config", {"scenario": {"adapter": "tiger"}})
        assert workflow(tmp_path, "hstu")["timing"]["training"] is None
        store.set("config", {"scenario": {"adapter": "hstu"}})
        store.record_step("001", "run_training", "running", {"scope_id": "001:../../000"})
        assert workflow(tmp_path, "hstu")["timing"]["training"] is None


@pytest.mark.parametrize(("scope", "location", "kind", "cap"), [
    ("001", "001", "formal", 50),
    ("000", "000", "baseline", 50),
    ("001::attempt-2", "001/attempts/2", "formal", 50),
    ("001:exp-001-r1::attempt-3", "001/experiments/exp-001-r1/attempts/3", "formal", 12),
    ("001:probe-001-r1-0", "001/experiments/probe-001-r1-0", "probe", 1),
])
def test_source_training_follows_scoped_job_and_worker_limit(tmp_path, monkeypatch, scope, location, kind, cap):
    root = tmp_path / "runs/research"
    experiment = root / "rounds" / location
    trainer = experiment / "workspace/train.py"
    trainer.parent.mkdir(parents=True)
    pinned = b'    parser.add_argument("--epochs", type=int, default=0)\n'
    epochs = cap if kind != "probe" else 50
    trainer.write_bytes(pinned.replace(b"default=0", f"default={epochs}".encode()).replace(b"\n", b"\r\n"))
    monkeypatch.setattr(timing, "_PINNED_HSTU_TRAINERS", {sha256(pinned).hexdigest()})
    job = experiment / "training"
    job.mkdir()
    receipt = {"argv": ["python", "-I", r"C:\src\tasks\hstu\worker.py", "train", "task.json",
                         str(trainer.parent), "artifacts", kind], "status": "running"}
    (job / "receipt.json").write_text(json.dumps(receipt))
    # Current job uses Python dict repr, unrelated stderr and independently appended partial lines.
    (job / "command.log").write_bytes(b"warning\n{'epoch': 0, 'seconds': 8.5}\n{'epoch': 1,")
    with RunStore(root) as store:
        store.set("config", {"scenario": {"adapter": "hstu", "protocol_id": "autorse-isolated-v3/hstu/test"}})
        store.set("status", "running")
        store.record_step(scope[:3], "run_training", "running", {"scope_id": scope})
        assert workflow(tmp_path, "research")["timing"]["training"] == {
            "completed_epochs": 1, "max_epochs": cap, "eta_seconds": round(8.5 * (cap - 1)),
        }
        receipt["status"] = "success"
        (job / "receipt.json").write_text(json.dumps(receipt))
        # Early stopping can finish below the cap before the controller closes its stage.
        assert workflow(tmp_path, "research")["timing"]["training"]["eta_seconds"] is None


def test_custom_source_progress_has_no_unverified_limit_or_stale_epoch(tmp_path):
    run = tmp_path / "runs/research"
    experiment = run / "rounds/001"
    job = experiment / "attempts/2/training"
    job.mkdir(parents=True)
    trainer = job.parent / "workspace/train.py"
    trainer.parent.mkdir()
    trainer.write_text("# custom trainer")
    (job / "receipt.json").write_text(json.dumps({"argv": [
        "python", "/tools/hstu/worker.py", "train", "task.json", str(trainer.parent), "artifacts", "formal",
    ], "status": "running"}))
    (job / "command.log").write_bytes(
        b"{'epoch': 55, 'seconds': 3.5, 'max_epochs': 100}\n{'epoch': 0, 'seconds': 1}\n"
        b"{'epoch': 56, 'seconds': __import__('time').time()}\n{'epoch': 57, 'seconds': 1e999}\n"
        b"{'epoch': 59, 'seconds': 12"
    )
    original_log = experiment / "training/command.log"
    original_log.parent.mkdir()
    original_log.write_text("{'epoch': 10, 'seconds': 4}\n")
    with RunStore(run) as store:
        store.set("config", {"scenario": {"adapter": "hstu", "protocol_id": "autorse-isolated-v3/hstu/test"}})
        store.set("status", "running")
        store.record_step("001", "run_training", "running", {"scope_id": "001::attempt-2"})
        tick = workflow(tmp_path, "research")["timing"]["training"]
        assert tick == {"completed_epochs": 56, "max_epochs": None, "eta_seconds": None}
        (job / "command.log").write_bytes(b"")
        assert workflow(tmp_path, "research")["timing"]["training"] is None
