"""Run the submitted decoder on blind validation histories before full inference."""
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import source_protocol
from .protocol import file_hash, input_fingerprint, write_json


VERSION = 1
DECODING_USERS = 32


def control_requirement(control):
    if control is None:
        return None
    requirement = {key: control[key] for key in ("experiment_id", "parameters", "user_count")}
    minimum = control.get("min_changed_users")
    if minimum is not None:
        if type(minimum) is not int or not 0 < minimum <= requirement["user_count"]:
            raise ValueError("Invalid minimum changed-user requirement")
        requirement["min_changed_users"] = minimum
    return requirement


def verify_receipt(output, identity, requirement, parent_sha256, users):
    """Validate the trusted checks expected from the plan before accepting their digest."""
    path = output / "decoding_preflight.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing TIGER decoding preflight receipt.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("version") != VERSION or
            any(record.get(key) != identity[key] for key in ("protocol_id", "candidate_source_sha256", "checkpoint_sha256"))):
        raise ValueError("TIGER decoding preflight receipt identity or version differs.")
    decoding_users = min(DECODING_USERS, len(users))
    if requirement is not None and requirement.get("min_changed_users") is not None:
        decoding_users = max(decoding_users, requirement["user_count"])
    expected = [("decoding", decoding_users)]
    if requirement is not None:
        expected.append(("parent_ranking", requirement["user_count"]))
    elif parent_sha256 is not None:
        raise ValueError("Unexpected TIGER preflight parent archive.")
    checks = record.get("checks")
    if not isinstance(checks, list) or len(checks) != len(expected):
        raise ValueError("TIGER decoding preflight lacks the required checks.")
    for check, (name, count) in zip(checks, expected):
        selected = io.BytesIO()
        np.save(selected, users[:count], allow_pickle=False)
        if (not isinstance(check, dict) or check.get("name") != name or not 0 < count <= len(users)
                or check.get("passed") is not True or check.get("users") != count
                or check.get("user_ids_sha256") != hashlib.sha256(selected.getvalue()).hexdigest()
                or check.get("generated_beams") != count * 30 or not check.get("predictions_sha256")):
            raise ValueError("TIGER decoding preflight has an incomplete or invalid check.")
        if name == "parent_ranking" and (
                not parent_sha256 or check.get("parent_sha256") != parent_sha256
                or check.get("parent_id") != requirement["experiment_id"]
                or check.get("parameters") != requirement["parameters"] or check.get("mismatched_users") != 0):
            raise ValueError("TIGER decoding preflight parent ranking check differs from the plan.")
        if name == "decoding" and requirement is not None and requirement.get("min_changed_users") is not None:
            changed = check.get("changed_users")
            if (type(changed) is not int or not requirement["min_changed_users"] <= changed <= requirement["user_count"]
                    or check.get("comparison_users") != requirement["user_count"]
                    or check.get("parent_sha256") != parent_sha256
                    or check.get("parent_id") != requirement["experiment_id"]):
                raise ValueError("TIGER decoding preflight lacks the required measured ranking change.")
    return file_hash(path)


def check_decoding(source, view, weights, recipe, receipt, output, parent_control=None):
    # This data view belongs exclusively to this evaluation job. Keep all histories
    # available for feature building, and reduce only the official query population.
    ids_path = view / "validation/user_ids.npy"
    meta_path = view / "metadata.json"
    original_ids, original_metadata = ids_path.read_bytes(), meta_path.read_bytes()
    users = np.load(ids_path, allow_pickle=False)
    if not len(users):
        raise ValueError("TIGER validation has no users for the decoding check.")
    checks = [("decoding", min(DECODING_USERS, len(users)), None)]
    parent_top = None
    if parent_control is not None:
        requirement = control_requirement(parent_control)
        count = parent_control["user_count"]
        if count > len(users):
            raise source_protocol.InvalidCandidate(
                f"Parent control requires {count} users but the task has {len(users)}."
            )
        path = Path(parent_control["predictions"])
        if file_hash(path) != parent_control["sha256"]:
            raise ValueError("Archived parent predictions changed before the ranking control.")
        with np.load(path, allow_pickle=False) as parent:
            if not np.array_equal(parent["user_ids"], users) or parent["top_items"].shape != (len(users), 10):
                raise ValueError("Archived parent predictions do not match the validation population.")
            parent_top = parent["top_items"][:count]
        frozen = source_protocol.calibration_parameters(output / "calibration.json") if receipt.get("calibration") else {}
        checks.append(("parent_ranking", count, {**frozen, **parent_control["parameters"]}))
        if requirement.get("min_changed_users") is not None:
            checks[0] = ("decoding", max(checks[0][1], count), None)

    record = {"version": VERSION, "protocol_id": receipt["protocol_id"], "candidate_source_sha256": receipt["candidate_source_sha256"],
              "checkpoint_sha256": receipt["checkpoint_sha256"], "checks": []}
    receipt_path = output / "decoding_preflight.json"
    try:
        for name, count, parameters in checks:
            selected = users[:count]
            np.save(ids_path, selected)
            write_json(meta_path, {**json.loads(original_metadata), "validation_queries": count})
            evidence = {"name": name, "users": count, "user_ids_sha256": file_hash(ids_path), "passed": False}
            if name == "parent_ranking":
                evidence.update(parent_id=parent_control["experiment_id"], parent_sha256=parent_control["sha256"],
                                parameters=parent_control["parameters"])
            record["checks"].append(evidence)
            write_json(receipt_path, record)
            with tempfile.TemporaryDirectory(dir=view.parent) as temp:
                private = Path(temp)
                scratch = private / "output"
                scratch.mkdir()
                shutil.copyfile(weights, scratch / "checkpoint.pt")
                source_protocol.stage_calibration_for_prediction(output, receipt, private, parameters=parameters)
                source_protocol.launch_child("evaluate", source, view, scratch,
                                             {**recipe, "data_sha256": input_fingerprint(view)})
                if file_hash(scratch / "checkpoint.pt") != receipt["checkpoint_sha256"]:
                    raise source_protocol.InvalidCandidate("Candidate changed the checkpoint during decoding preflight.")
                prediction_path = scratch / "validation.npz"
                with np.load(prediction_path, allow_pickle=False) as predicted:
                    top = predicted["top_items"]
                    if not np.array_equal(predicted["user_ids"], selected) or top.shape != (count, 10):
                        raise source_protocol.InvalidCandidate("Decoding preflight returned misaligned predictions.")
                    if name == "parent_ranking":
                        differences = int(np.count_nonzero(np.any(top != parent_top, axis=1)))
                        evidence["mismatched_users"] = differences
                        if differences:
                            write_json(receipt_path, record)
                            raise source_protocol.InvalidCandidate(
                                f"Neutral settings changed the parent's top-10 order for {differences}/{count} users."
                            )
                    if name == "decoding" and parent_control is not None and parent_control.get("min_changed_users") is not None:
                        compared = parent_control["user_count"]
                        changed = int(np.count_nonzero(np.any(top[:compared] != parent_top, axis=1)))
                        evidence.update(changed_users=changed, comparison_users=compared,
                                        parent_id=parent_control["experiment_id"], parent_sha256=parent_control["sha256"])
                        if changed < parent_control["min_changed_users"]:
                            write_json(receipt_path, record)
                            raise source_protocol.InvalidCandidate(
                                f"Normal settings changed {changed}/{compared} rankings; "
                                f"the plan requires at least {parent_control['min_changed_users']}."
                            )
                observed = json.loads((scratch / "inference.json").read_text(encoding="utf-8"))
                evidence.update(generated_beams=observed["generated_beams"], predictions_sha256=file_hash(prediction_path))
                if evidence["generated_beams"] != count * 30:
                    raise source_protocol.InvalidCandidate(f"Decoding preflight expected {count * 30} beams.")
                evidence["passed"] = True
                write_json(receipt_path, record)
    finally:
        ids_path.write_bytes(original_ids)
        meta_path.write_bytes(original_metadata)
