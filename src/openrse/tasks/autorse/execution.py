"""Resolve research execution requests without changing the fixed scorer protocol."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _values(value):
    if value is None:
        return {}
    return value.model_dump(exclude_defaults=True, exclude_none=True) if hasattr(value, "model_dump") else dict(value)


def base_protocol_id(protocol):
    return re.sub(r"/execution-[0-9a-f]{64}$", "", protocol)


def execution_protocol_id(base, spec):
    """Keep the original full protocol for defaults; isolate formal training recipes."""
    values = _values(spec)
    values = {key: value for key, value in values.items()
              if value is not None and key != "timeout_seconds" and value != {}
              and not (key == "initialization" and value == "fresh")}
    original = base_protocol_id(base)
    return original + "/execution-" + digest(values) if values else original


def resolve_execution_spec(scenario, kind, execution=None):
    """Resolve effective controls without inspecting source paths or writing receipts."""
    base = _values(getattr(scenario, "execution", None))
    formal = dict(base)
    fixed = getattr(scenario, "adapter", None) == "tiger" and getattr(scenario, "training_mode", None) != "retrain"
    if kind == "probe":
        probe = _values(getattr(scenario, "probe_execution", None))
        if fixed:
            probe.setdefault("max_evaluation_users", 256)
        elif probe.get("max_optimizer_steps") is None and probe.get("max_epochs") is None:
            probe["max_optimizer_steps"] = min(20, base.get("max_optimizer_steps", 20))
        for key in ("max_optimizer_steps", "max_epochs", "max_evaluation_users", "timeout_seconds", "training_user_limit"):
            if key in probe and key in base and probe[key] > base[key]:
                raise ValueError(f"Probe {key} exceeds the task's configured limit")
        base.update(probe)
    proposed = _values(execution)
    partition = formal.get("validation_split")
    if base.get("validation_split") != partition or proposed.get("validation_split", partition) != partition:
        raise ValueError("Validation split is fixed by the task")
    if partition:
        if scenario.adapter != "hstu" or scenario.source_mode != "source":
            raise ValueError("Probe/select validation requires the HSTU source task")
        short = _values(scenario.probe_execution).get("max_optimizer_steps")
        full = formal.get("max_optimizer_steps")
        if not short or not full or short >= full:
            raise ValueError("Set explicit HSTU probe and full step limits with probe < full")
        if base.get("max_optimizer_steps") != (short if kind == "probe" else full):
            raise ValueError("HSTU trial must use the fixed step budget")
        if proposed.get("max_optimizer_steps", base["max_optimizer_steps"]) != base["max_optimizer_steps"]:
            raise ValueError("A candidate cannot change the HSTU trial step budget")
        if any(values.get(name) is not None for values in (base, proposed)
               for name in ("entrypoint", "max_epochs", "max_evaluation_users")):
            raise ValueError("HSTU ranking trials use the native entrypoint and fixed users and steps")
        if base.get("training_user_limit") != formal.get("training_user_limit"):
            raise ValueError("HSTU trial training users must match full retraining")
        if proposed.get("training_user_limit", formal.get("training_user_limit")) != formal.get("training_user_limit"):
            raise ValueError("A candidate cannot change the HSTU training population")
        if base.get("parameters") != formal.get("parameters"):
            raise ValueError("HSTU trial configuration cannot override the shared formal parameters")
        if any(key.removeprefix("--").replace("_", "-") == "patience"
               for values in (base, proposed) for key in values.get("parameters", {})):
            raise ValueError("HSTU ranking trials control checkpoint selection")
    if fixed:
        for values in (base, proposed):
            if any(values.get(key) is not None for key in ("max_optimizer_steps", "max_epochs", "training_user_limit")):
                raise ValueError("Fixed-checkpoint TIGER does not train; specify max_evaluation_users for a probe")
            if values.get("initialization") not in (None, "pretrained"):
                raise ValueError("Fixed TIGER must reuse its pretrained checkpoint; fresh initialization is not allowed")
        base["initialization"] = "pretrained"
        proposed["initialization"] = "pretrained"
    for key in ("max_optimizer_steps", "max_epochs", "max_evaluation_users", "timeout_seconds"):
        if key in proposed and key in base and proposed[key] > base[key]:
            raise ValueError(f"Execution {key} exceeds the task's configured limit")
    for key in ("training_user_limit", "initialization"):
        if key in proposed and key in base and proposed[key] != base[key]:
            raise ValueError(f"Execution {key} differs from the fixed task control")
    parameters = {**base.get("parameters", {}), **proposed.get("parameters", {})}
    resolved = {**base, **proposed, "initialization": proposed.get("initialization", base.get("initialization", "fresh")),
                "parameters": parameters}
    if kind != "probe" and resolved.get("max_evaluation_users") is not None:
        raise ValueError("Formal evaluation cannot reduce the fixed validation population")
    return resolved


def resolve_execution(scenario, plan, workspace, artifacts):
    """Persist the exact bounded request consumed by the task worker.

    A plan can tighten a task's limits. The selected training population and
    initialization are task controls and cannot change between formal candidates.
    """
    kind = getattr(plan, "kind", "formal")
    resolved = resolve_execution_spec(scenario, kind, getattr(getattr(plan, "details", None), "execution", None))
    entry = resolved.get("entrypoint")
    if entry:
        relative = PurePosixPath(entry.replace("\\", "/"))
        path = (Path(workspace) / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(Path(workspace).resolve()) or not path.is_file():
            raise ValueError("Execution entrypoint must be an existing candidate-relative file")
    request = {"version": 1, "kind": kind, "execution": resolved,
               "protocol_id": scenario.protocol_id, "formal_execution": _values(getattr(scenario, "execution", None)),
               "step_counting": "completed training update cycles; optimizer_step_calls recorded separately"}
    request["sha256"] = digest(request)
    destination = Path(artifacts) / "execution.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != request:
            raise ValueError("Execution request differs from the attempt's frozen request")
        # Training commits bind the original bytes, including parameter order.
        return request
    destination.write_text(json.dumps(request, indent=2), encoding="utf-8")
    return request


def read_request(path):
    request = json.loads(Path(path).read_text(encoding="utf-8"))
    actual = dict(request)
    expected = actual.pop("sha256", None)
    if not expected or digest(actual) != expected:
        raise ValueError("Execution request identity mismatch")
    return request


def validate_execution_receipt(request, observed, *, task=None, candidate_argv=None):
    if observed.get("request_sha256") != request["sha256"]:
        raise ValueError("Training did not consume the frozen execution request")
    spec = request["execution"]
    steps = observed.get("optimizer_steps")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Missing actual training update-cycle count")
    if spec.get("max_optimizer_steps") is not None and steps > spec["max_optimizer_steps"]:
        raise ValueError("Training exceeded max_optimizer_steps")
    if spec.get("validation_split") and steps != spec["max_optimizer_steps"]:
        raise ValueError("HSTU ranking trial finished before its fixed step budget")
    if spec.get("max_epochs") is not None:
        epochs = observed.get("stage_epochs")
        if (not isinstance(epochs, dict) or not epochs
                or any(not isinstance(name, str) or type(count) is not int or not 0 < count <= spec["max_epochs"]
                       for name, count in epochs.items())):
            raise ValueError("Missing epoch observations or training exceeded max_epochs")
    if spec.get("training_user_limit") is not None and (
            not 0 < observed.get("training_user_count", 0) <= spec["training_user_limit"]
            or not observed.get("training_users_sha256")):
        raise ValueError("Missing or invalid training-user identity")
    if observed.get("initialization") != spec.get("initialization", "fresh"):
        raise ValueError("Training initialization differs from the request")
    if observed.get("unaccounted_optimizer_step_calls", 0) != 0:
        raise ValueError("Optimizer updates bypassed the execution-budget training loops")
    if task and spec.get("parameters"):
        from .execution_support import parameter_contract
        if parameter_contract(task)["encoding"] == "scalar_cli":
            if not isinstance(candidate_argv, list) or not candidate_argv:
                raise ValueError("Missing actual candidate command for requested execution parameters")
            actual = {}
            for index, argument in enumerate(candidate_argv[:-1]):
                if isinstance(argument, str) and argument.startswith("--"):
                    actual[argument[2:].replace("_", "-")] = candidate_argv[index + 1]
            for name, value in spec["parameters"].items():
                key = name.removeprefix("--").replace("_", "-")
                supplied = actual.get(key)
                matches = str(supplied) == str(value)
                if type(value) in (int, float) and supplied is not None:
                    try:
                        matches = float(supplied) == value
                    except (ValueError, TypeError):
                        matches = False
                if not matches:
                    raise ValueError(f"Candidate command did not consume execution parameter {name}")
