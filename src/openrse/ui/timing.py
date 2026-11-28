"""Read workbench timers from the controller journal and the active training job."""

import ast
from collections import deque
from hashlib import sha256
import json
import math
import re
from statistics import mean


# HSTU train.py from AutoRSE 369a5f0 and its Windows loader patch. Ignore only
# integer CLI defaults for this fingerprint; the verified loop uses args.epochs.
_INTEGER_DEFAULT = re.compile(rb'(?m)^(    parser\.add_argument\("--([a-z0-9-]+)", type=int, default=)([0-9]+)(\))$')
_PINNED_HSTU_TRAINERS = {
    "b7a42fb771634a7e13ee0b31c2bdc56e5d285c08b4348c64c1080b5eee0519d2",
    "d654d7d05ccf5c820a39a85235d48012ab663a7e09450c805f51930e6d1500f7",
}


def _training_location(directory, round_id, scope):
    match = re.fullmatch(
        r"([0-9]{3,})(?::([A-Za-z0-9][A-Za-z0-9_.-]*))?(?:::attempt-([1-9][0-9]*))?", scope
    )
    if not match or match[1] != round_id:
        return None
    experiment = directory / "rounds" / round_id
    if match[2]:
        experiment = experiment / "experiments" / match[2]
    if match[3]:
        experiment = experiment / "attempts" / match[3]
    return experiment


def _local_file(path, directory):
    return path.resolve().is_relative_to(directory) and path.is_file()


def _source_epoch_limit(experiment, directory, receipt):
    argv = receipt.get("argv")
    if not isinstance(argv, list) or len(argv) < 6 or not all(isinstance(arg, str) for arg in argv):
        return None
    if (not argv[-6].replace("\\", "/").endswith("/hstu/worker.py") or argv[-5] != "train"
            or argv[-1] not in {"baseline", "formal", "probe"}):
        return None
    trainer = experiment / "workspace/train.py"
    if not _local_file(trainer, directory) or trainer.stat().st_size > 16_384:
        return None
    code = trainer.read_bytes().replace(b"\r\n", b"\n")
    template = _INTEGER_DEFAULT.sub(rb"\g<1>0\4", code)
    if sha256(template).hexdigest() not in _PINNED_HSTU_TRAINERS:
        return None
    if argv[-1] == "probe":
        return 1
    for match in _INTEGER_DEFAULT.finditer(code):
        if match[2] == b"epochs" and len(match[3]) <= 9:
            return int(match[3])
    return None


def _epoch_progress(log, max_epochs, terminal, *, legacy):
    # Tail independent supervisor output without repeatedly scanning a growing run log.
    tail_bytes = 256 * 1024
    with log.open("rb") as stream:
        end = stream.seek(0, 2)
        start = max(0, end - tail_bytes)
        stream.seek(max(0, start - 1))
        lines = stream.read(end - stream.tell()).split(b"\n")[:-1]
        if start:
            lines = lines[1:]
    durations = deque(maxlen=5)
    completed = 0
    for line in lines:
        if not line.startswith(b"{") or len(line) > 8192:
            continue
        try:
            entry = json.loads(line) if legacy else ast.literal_eval(line.decode("utf-8").strip())
            epoch, seconds = entry["epoch"], entry["seconds"]
            if (type(epoch) is int and epoch >= completed and (max_epochs is None or epoch < max_epochs)
                    and type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0):
                completed = epoch + 1
                durations.append(float(seconds))
        except (KeyError, TypeError, ValueError, SyntaxError, OverflowError, RecursionError):
            continue
    if not durations:
        return None
    eta = None
    if max_epochs is not None and not terminal:
        estimate = mean(durations) * (max_epochs - completed)
        eta = round(estimate) if math.isfinite(estimate) else None
    return {"completed_epochs": completed, "max_epochs": max_epochs, "eta_seconds": eta}


def _hstu_training(directory, round_id, scope, protocol):
    experiment = _training_location(directory, round_id, scope)
    if experiment is None:
        return None
    try:
        directory = directory.resolve()
        source = (protocol or "").startswith("autorse-isolated-")
        legacy_log = experiment / "task-work/datasets/beauty/working/experiment_log.jsonl"
        if not source and _local_file(legacy_log, directory):
            return _epoch_progress(legacy_log, 50, False, legacy=True)
        log = experiment / "training/command.log"
        if not _local_file(log, directory):
            return None
        receipt = {}
        path = experiment / "training/receipt.json"
        if _local_file(path, directory):
            try:
                value = json.loads(path.read_bytes())
                if isinstance(value, dict):
                    receipt = value
            except ValueError:
                pass  # Partial/unknown receipts cannot establish a cap.
        limit = _source_epoch_limit(experiment, directory, receipt)
        terminal = receipt.get("status") in {"success", "failed", "timed_out", "interrupted"}
        return _epoch_progress(log, limit, terminal, legacy=False)
    except (OSError, RuntimeError):
        return None


def workflow_timing(directory, events, run):
    timing = {"started_at": events[0]["timestamp"] if events else None,
              "ended_at": None, "step": None, "training": None}
    if not events:
        return timing
    if run["status"] in {"completed", "partial", "failed", "stopped", "interrupted"}:
        timing["ended_at"] = events[-1]["timestamp"]
        return timing
    if run["status"] != "running":
        return timing

    # A proposal may still be running after its nested probe has finished.
    closed = set()
    for event in reversed(events):
        if event["kind"] != "step":
            continue
        details = event["details"]
        round_id, name = details["round_id"], details["step"]
        scope = details.get("details", {}).get("scope_id") or round_id
        key = (round_id, scope, name)
        if details["status"] != "running":
            closed.add(key)
        elif key not in closed:
            timing["step"] = {"round_id": round_id, "name": name, "started_at": event["timestamp"]}
            if name == "run_training" and run["adapter"] == "hstu":
                timing["training"] = _hstu_training(directory, round_id, scope, run.get("protocol"))
            break
    return timing
