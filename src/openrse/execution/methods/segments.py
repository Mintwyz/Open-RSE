"""Task-defined stable group membership with independent parent/candidate scoring."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Literal

import numpy as np
from pydantic import Field

from openrse.contracts import Contract, ResearchFeedback, ResultAnalysis
from openrse.execution.interfaces import AnalysisInput
from openrse.methods import MethodServices
from openrse.runtime.budget import BudgetExceeded
from openrse.runtime.environment import run_local_observer
from openrse.runtime.workspace import file_digest, source_digest
from openrse.workflow import write_json


class SegmentProgram(Contract):
    python_source: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    membership_policy: Literal["partition", "overlapping"] = "partition"
    task: str | None = None
    definition_id: str | None = None


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _timeout(services):
    ledger = getattr(services.jobs, "ledger", None)
    remaining = ledger.remaining_seconds() if ledger else 120
    if remaining <= 0:
        raise BudgetExceeded("Deadline before segment diagnostics", scope="deadline")
    return min(120, remaining)


def _tree(path):
    result = {}
    for file in sorted(path.rglob("*")):
        if file.is_symlink():
            raise ValueError("Segment metadata cannot contain links")
        if file.is_file():
            result[file.relative_to(path).as_posix()] = file_digest(file)
    return result


def _unavailable(reason, evidence=()):
    return ResearchFeedback(kind="segments", summary="Segment diagnostics unavailable: " + reason,
                            values={"status": "unavailable", "reason": reason}, evidence=list(evidence))


def parent_segment_evidence(parent, protocol_id, metric):
    """Read only aggregate scores bound to the measured parent's frozen output."""
    if parent.protocol_id != protocol_id or parent.analysis_status != "complete" or not parent.analysis:
        return None
    predictions = parent.artifacts.files.get("validation")
    feedback = next((item for item in parent.analysis.feedback if item.kind == "segments"), None)
    if predictions is None or feedback is None or not feedback.evidence:
        return None
    root = predictions.parent.parent / "segments"
    receipt = root / "receipt.json"
    values = feedback.values
    if values.get("status") not in {"available", "partial"}:
        return None
    try:
        if receipt.is_symlink() or Path(feedback.evidence[0]).resolve() != receipt.resolve():
            return None
        if receipt.stat().st_size > 256_000:
            return None
        raw = receipt.read_bytes()
        recorded = json.loads(raw)
        if recorded["feedback"] != feedback.model_dump(mode="json"):
            return None
        if not parent.code_version or source_digest(parent.artifacts.workspace) != parent.code_version:
            return None
        # Bind to the scorer's recorded identities. Knowledge retrieval needs no
        # access to the raw predictions or formal validation labels.
        for role, name in (("current", "validation"), ("truth", "truth")):
            digest = parent.artifacts.hashes.get(name)
            if not digest or values["artifacts"][role] != digest:
                return None
        for name in ("program.json", "group.py", "membership.json"):
            path = root / name
            if path.is_symlink() or file_digest(path) != recorded["files"][name]:
                return None
        groups = {}
        for name, row in values["groups"].items():
            current = row["current"]
            if current["status"] == "available" and metric in current["metrics"]:
                score = current["metrics"][metric]
                if type(row["rows"]) is not int or row["rows"] <= 0 or not math.isfinite(score):
                    return None
                groups[name] = {"rows": row["rows"], "score": score}
        if not groups or len(groups) > 20:
            return None
        return {"experiment_id": parent.experiment_id, "code_version": parent.code_version,
                "protocol_id": protocol_id, "metric": metric, "status": values["status"],
                "membership_policy": values["membership_policy"], "total_rows": values["total_rows"],
                "coverage": values["coverage"], "groups": groups,
                "definition_id": values.get("definition_id"),
                "membership_sha256": values.get("membership_sha256"),
                "receipt_sha256": hashlib.sha256(raw).hexdigest()}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def _public_view(services, request, directory, data):
    """Reuse the trusted inference views; grouping code never receives truth."""
    source = Path(__file__).parents[2] / "tasks/autorse/views.py"
    driver = directory / "prepare_metadata.py"
    driver.write_text("import runpy,sys\nfrom pathlib import Path\n"
                      "module=runpy.run_path(sys.argv[1])\n"
                      "module['build_view'](sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), training=False)\n",
                      encoding="utf-8")
    view = directory / "public"
    task = services.adapter.observation_view_type
    if request.ctx.scenario.docker_source:
        from openrse.runtime.isolation import Mount, run_isolated
        result = run_isolated(["python", "-B", "/prepare.py", "/views.py", task, "/data", "/output/public"],
            [Mount(driver, "/prepare.py"), Mount(source, "/views.py"), Mount(data, "/data"),
             Mount(directory, "/output", True)], cwd="/tmp", gpu=False, timeout=_timeout(services),
            capture_output=True, check=False)
    else:
        result = run_local_observer(request.ctx.scenario.python,
            [driver.resolve(), source.resolve(), task, data.resolve(), view.resolve()],
            directory, _timeout(services), gpu=False)
    (directory / "metadata.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise ValueError("Public metadata projection failed; inspect metadata.log")
    return view


def validate_membership(raw, ids, policy):
    if policy not in {"partition", "overlapping"}:
        raise ValueError("Unknown group membership policy")
    if not isinstance(raw, dict) or set(raw) - {"groups", "unavailable_reason"}:
        raise ValueError("Invalid group membership document")
    if raw.get("unavailable_reason"):
        if raw.get("groups") or not isinstance(raw["unavailable_reason"], str):
            raise ValueError("Unavailable groups cannot contain measurements")
        return {}
    groups = raw.get("groups")
    if not isinstance(groups, dict) or not 1 <= len(groups) <= 20:
        raise ValueError("Require between one and twenty named groups")
    lookup = {value: row for row, value in enumerate(ids.tolist())}
    if len(lookup) != len(ids):
        raise ValueError("Validation row IDs are not unique")
    used, output = set(), {}
    for name, values in groups.items():
        if (not isinstance(name, str) or not name.strip() or len(name) > 120
                or not isinstance(values, list) or not values
                or any(type(value) not in (int, str) for value in values)):
            raise ValueError("Invalid named group or row IDs")
        members = set(values)
        if len(members) != len(values) or not members <= lookup.keys():
            raise ValueError("Group contains duplicate or unknown row IDs")
        if policy == "partition" and used & members:
            raise ValueError("Partition groups overlap")
        used.update(members)
        output[name] = np.array(sorted(lookup[value] for value in members), dtype=np.int64)
    if policy == "partition" and used != lookup.keys():
        raise ValueError("Partition does not cover all validation rows")
    return output


def _subset_score(scorer, predictions, truth, indices, directory, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    count = len(truth.get("ids", truth.get("user_ids")))
    for name, arrays in (("predictions", predictions), ("truth", truth)):
        np.savez(directory / (name + ".npz"), **{
            key: value[indices] if value.ndim and value.shape[0] == count else value
            for key, value in arrays.items()})
    write_json(directory / "metrics.json", metadata)
    try:
        values = scorer(directory / "predictions.npz", directory / "truth.npz")
        if not values or any(type(value) not in (float, int) or not math.isfinite(value) for value in values.values()):
            raise ValueError("Scorer returned invalid metrics")
    except ValueError as exc:
        # Single-class AUC or missing IntSR scenarios has no valid metric; never substitute zero.
        return {"status": "unavailable", "reason": str(exc)}
    return {"status": "available", "metrics": values}


def diagnose_segments(services, request):
    if request.artifacts is None:
        return _unavailable("no frozen evaluation artifacts")
    adapter, ctx = services.adapter, request.ctx
    scorer = getattr(adapter, "score", None)
    manifest = getattr(adapter, "manifest", {})
    if not callable(scorer) or not manifest.get("input") or not getattr(adapter, "observation_view_type", None):
        return _unavailable("task lacks a trusted scorer or public metadata")
    data = Path(manifest["input"])
    if not data.is_dir():
        return _unavailable("public metadata directory is missing")
    artifacts = request.artifacts
    paths = {"current": artifacts / "validation.npz", "truth": artifacts / "truth.npz"}
    parent = ctx.champion if request.plan.kind != "baseline" else None
    if parent:
        if parent.protocol_id != request.plan.protocol_id:
            raise ValueError("Parent segment protocol differs from candidate")
        paths["parent"] = parent.artifacts.files["validation"]
        if file_digest(paths["parent"]) != parent.artifacts.hashes["validation"]:
            raise ValueError("Parent predictions changed before segmentation")
    if any(not path.is_file() for path in paths.values()):
        return _unavailable("prediction or truth archive is missing")
    hashes = {name: file_digest(path) for name, path in paths.items()}
    arrays = {}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as archive:
            arrays[name] = {key: archive[key] for key in archive.files}
    truth = arrays["truth"]
    ids = truth.get("ids", truth.get("user_ids"))
    if ids is None or ids.ndim != 1 or not len(ids):
        raise ValueError("Segment diagnostics require ordered validation IDs")
    for name in ("current", "parent"):
        if name in arrays and not np.array_equal(ids, arrays[name].get("ids", arrays[name].get("user_ids"))):
            raise ValueError("Prediction identities differ from segment truth")
    root = artifacts.parent / "segments"
    root.mkdir(exist_ok=True)
    identity = _hash({"plan": request.plan.model_dump(mode="json"), "artifacts": hashes,
                      "data": manifest.get("data_sha256"), "goal": ctx.scenario.goal})
    receipt_path = root / "receipt.json"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (saved["identity"] != identity or any(file_digest(root / key) != value for key, value in saved["files"].items())
                or _hash(_tree(root / "public")) != saved["feedback"]["values"]["metadata_sha256"]):
            raise ValueError("Cached segment evidence changed")
        return ResearchFeedback.model_validate(saved["feedback"])
    public = root / "public"
    public_receipt = root / "metadata.receipt.json"
    if public.exists() and not public_receipt.is_file():
        raise ValueError("Incomplete public metadata projection requires inspection before retry")
    if not public.exists():
        try:
            _public_view(services, request, root, data)
        except (ValueError, OSError, subprocess.TimeoutExpired):
            return _unavailable("could not construct the label-free public metadata view", [str(root / "metadata.log")])
        write_json(public_receipt, {"files": _tree(public)})
    metadata_hashes = _tree(public)
    if json.loads(public_receipt.read_text())["files"] != metadata_hashes:
        raise ValueError("Public metadata changed after projection")
    clean = {key: value for key, value in arrays["current"].items()
             if key in {"ids", "user_ids", "scores", "top", "top_items", "groups"}}
    np.savez(root / "predictions.npz", **clean)
    write_json(root / "row_ids.json", ids.tolist())
    packet = {"public_metadata": str(public.resolve()), "predictions": str((root / "predictions.npz").resolve()),
              "row_ids": str((root / "row_ids.json").resolve()), "output": str((root / "membership.json").resolve())}
    inputs = {"identity": identity, "metadata_hashes": metadata_hashes}
    program_path = root / "program.json"
    if program_path.exists():
        saved = json.loads(program_path.read_text(encoding="utf-8"))
        if saved["inputs"] != inputs:
            raise ValueError("Segment program inputs changed")
        program = SegmentProgram.model_validate(saved["program"])
    else:
        provider = getattr(adapter, "segment_program", None)
        if not callable(provider):
            return _unavailable("task has no fixed grouping definition")
        program = SegmentProgram.model_validate(provider())
        write_json(program_path, {"inputs": inputs, "program": program.model_dump(mode="json")})
    if program.task is not None:
        packet["task"] = program.task
    script = root / "group.py"
    compile(program.python_source, "group.py", "exec")
    script.write_text(program.python_source, encoding="utf-8")
    input_path = root / "input.json"
    if ctx.scenario.docker_source:
        from openrse.runtime.isolation import Mount, run_isolated
        output = root / "output"
        output.mkdir(exist_ok=True)
        packet.update(public_metadata="/public", predictions="/predictions.npz", row_ids="/row_ids.json",
                      output="/output/membership.json")
        write_json(input_path, packet)
        response = run_isolated(["python", "-B", "/group.py", "/input.json"],
            [Mount(script, "/group.py"), Mount(input_path, "/input.json"), Mount(public, "/public"),
             Mount(root / "predictions.npz", "/predictions.npz"), Mount(root / "row_ids.json", "/row_ids.json"),
             Mount(output, "/output", True)], cwd="/tmp", gpu=False, timeout=_timeout(services), capture_output=True, check=False)
        if (output / "membership.json").is_file():
            shutil.copyfile(output / "membership.json", root / "membership.json")
    else:
        write_json(input_path, packet)
        response = run_local_observer(ctx.scenario.python, [script.resolve(), input_path.resolve()], root, _timeout(services), gpu=False)
    (root / "group.log").write_text(response.stdout + "\n" + response.stderr, encoding="utf-8")
    membership = root / "membership.json"
    if (response.returncode or len(response.stdout) > 65536 or not membership.is_file()
            or membership.is_symlink() or membership.stat().st_size > 64_000_000):
        raise ValueError("Grouping program did not produce a bounded membership file")
    if _tree(public) != metadata_hashes or {name: file_digest(path) for name, path in paths.items()} != hashes:
        raise ValueError("Grouping program changed frozen input evidence")
    raw = json.loads(membership.read_text(encoding="utf-8"))
    groups = validate_membership(raw, ids, program.membership_policy)
    if not groups:
        feedback = _unavailable(raw["unavailable_reason"], [str(program_path), str(membership)])
        feedback.values["metadata_sha256"] = _hash(metadata_hashes)
        write_json(receipt_path, {"identity": identity, "files": {name: file_digest(root / name)
            for name in ("program.json", "group.py", "membership.json")}, "feedback": feedback.model_dump(mode="json")})
        return feedback
    results = {}
    for index, (name, indices) in enumerate(groups.items()):
        result = {"rows": len(indices)}
        for label in ("current", "parent"):
            if label not in arrays:
                continue
            meta_path = paths[label].parent / "metrics.json"
            metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            result[label] = _subset_score(scorer, arrays[label], truth, indices, root / "scores" / str(index) / label, metadata)
        if all(result.get(label, {}).get("status") == "available" for label in ("current", "parent")):
            result["delta"] = {key: value - result["parent"]["metrics"][key]
                               for key, value in result["current"]["metrics"].items()}
        results[name] = result
    statuses = [row[label]["status"] for row in results.values() for label in ("current", "parent") if label in row]
    status = "available" if all(value == "available" for value in statuses) else (
        "partial" if "available" in statuses else "unavailable")
    feedback = ResearchFeedback(kind="segments", summary="Task-defined groups scored with the fixed task evaluator.",
        evidence=[str(receipt_path), str(program_path), str(membership)], values={"groups": results,
            "status": status,
            "membership_policy": program.membership_policy, "rationale": program.rationale,
            "coverage": len(set(np.concatenate(list(groups.values())).tolist())), "total_rows": len(ids),
            "artifacts": hashes, "metadata_sha256": _hash(metadata_hashes),
            "membership_sha256": file_digest(membership),
            "definition_id": program.definition_id,
            "evidence_level": "fixed_segment_diagnostics" if program.definition_id else "exploratory_segment_diagnostics"})
    write_json(receipt_path, {"identity": identity, "files": {name: file_digest(root / name)
        for name in ("program.json", "group.py", "membership.json")}, "feedback": feedback.model_dump(mode="json")})
    return feedback


class SegmentDiagnosticsMethod:
    """Compare protocol-defined population segments against the parent."""
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        if request.ctx.scenario.source_mode == "source":
            feedback = diagnose_segments(self.services, request)
            return ResultAnalysis(summary=feedback.summary, feedback=[feedback])
        diagnose = getattr(self.services.adapter, "segments", None)
        if diagnose is None or request.artifacts is None:
            raise ValueError("Task lacks segment evaluation evidence")
        feedback = diagnose(request)
        return ResultAnalysis(summary=feedback.summary, feedback=[feedback])
