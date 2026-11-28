"""Trusted training-loop limits, imported by prepared source and its launcher.

No request means an exact pass-through to the upstream training schedule.
"""

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re


CLI_RESERVED = {"seed", "random-seed", "include-validation", "checkpoint", "data", "data-root", "dataset",
                "epochs", "epoch", "max-users", "max-global-steps", "processed-dir", "output-dir", "model-path",
                "max-train-steps", "max-eval-steps", "pretrain-epoch", "finetune-epoch", "beam-size",
                "infer-batch-size", "num-workers", "data-dir"}
CONFIG_RESERVED = {"data_dir", "num_epochs", "seed", "num_workers"}


class ExecutionParameterError(ValueError):
    def __init__(self, parameter, code, message):
        self.parameter, self.code = parameter, code
        super().__init__(message)


def parameter_contract(task, training_mode="retrain"):
    """The launcher's encoding rules, not a finite set of research choices."""
    if task == "tiger" and training_mode != "retrain":
        return {"encoding": "none", "reserved_keys": [], "value_types": [],
                "instruction": "Fixed-checkpoint execution has no training parameters. Implement decoding/calibration in permitted candidate source."}
    if task == "rankmixer":
        return {"encoding": "config_keys", "reserved_keys": sorted(CONFIG_RESERVED),
                "value_types": ["JSON values"], "default_entrypoint": "train.py",
                "instruction": "Keys are exact candidate config.yaml keys. New keys may be implemented in source/config; after implementation every requested key must exist in that config. Protocol-owned keys are forbidden."}
    return {"encoding": "scalar_cli", "reserved_keys": sorted(CLI_RESERVED),
            "value_types": ["string", "integer", "finite number"],
            "default_entrypoint": {"intsr": "main.py", "onetrans": "scripts/train_kuaisar.py"}.get(task, "train.py"),
            "instruction": "Each parameter is encoded as --kebab-name VALUE (or a declared --snake_name spelling). "
                "Boolean switches, null, lists and objects are not supported here; implement such behavior in candidate source/defaults instead. "
                "Protocol-owned keys remain forbidden even when their value matches the protocol. Use typed execution fields for budgets. "
                "New CLI names are allowed in a plan, but must be implemented in the selected candidate entrypoint or its local imports before training. "
                "This map is executable CLI input, not a place for notes or proposed settings that the launcher cannot consume."}


def _declared_flags(root, entrypoint):
    """Inspect the selected entrypoint and local imports without executing code."""
    root = Path(root).resolve()
    entry = (root / entrypoint).resolve()
    if not entry.is_relative_to(root) or not entry.is_file():
        raise ValueError("Execution entrypoint must be an existing candidate-relative file")
    pending, seen, flags = [entry], set(), set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                flags.update(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
            modules = []
            if isinstance(node, ast.Import):
                modules = [(root, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = path.parent if node.level else root
                for _ in range(max(0, node.level - 1)):
                    base = base.parent
                module = node.module or ""
                modules = [(base, module), *((base, ".".join(filter(None, (module, alias.name)))) for alias in node.names)]
            for base, module in modules:
                target = base.joinpath(*module.split("."))
                for imported in (target.with_suffix(".py"), target / "__init__.py"):
                    if imported.is_file() and imported.resolve().is_relative_to(root):
                        pending.append(imported.resolve())
    return flags


def validate_parameters(parameters, contract, workspace=None, entrypoint=None):
    """Validate protocol/type rules now; validate new names only after implementation."""
    encoding = contract["encoding"]
    if encoding == "none":
        if parameters:
            raise ExecutionParameterError(next(iter(parameters)), "protocol_owned_execution_parameter",
                                          "Fixed-checkpoint execution does not accept training parameters")
        return {}
    normalized, seen = {}, set()
    for name, value in parameters.items():
        key = name.removeprefix("--").replace("_", "-") if encoding == "scalar_cli" else name
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", key):
            raise ExecutionParameterError(name, "invalid_execution_parameter_name", f"Invalid execution parameter name: {name}")
        if key in seen:
            raise ExecutionParameterError(name, "duplicate_execution_parameter", f"Duplicate normalized execution parameter: {name}")
        seen.add(key)
        if key in contract["reserved_keys"]:
            raise ExecutionParameterError(name, "protocol_owned_execution_parameter", f"Unsupported or protocol-owned execution parameter: {name}")
        if encoding == "scalar_cli" and (type(value) not in (str, int, float)
                or isinstance(value, float) and not math.isfinite(value)):
            raise ExecutionParameterError(name, "unsupported_execution_parameter_type",
                f"Execution parameter {name} requires a string, integer or finite number; boolean switches are not supported")
        if encoding == "config_keys":
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ExecutionParameterError(name, "unsupported_execution_parameter_type",
                                              f"Execution parameter {name} must be a finite JSON value") from exc
        normalized[name] = key
    if workspace is None or not parameters:
        return normalized
    if encoding == "config_keys":
        import yaml
        config = yaml.safe_load((Path(workspace) / "config.yaml").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or set(parameters) - set(config):
            raise ValueError("Unknown or protocol-owned RankMixer execution parameter")
        return normalized
    flags = _declared_flags(workspace, entrypoint or contract["default_entrypoint"])
    for name, key in normalized.items():
        flag = next((flag for flag in ("--" + key, "--" + key.replace("-", "_")) if flag in flags), None)
        if flag is None:
            raise ExecutionParameterError(name, "undeclared_execution_parameter",
                f"Execution parameter {name} has no declared CLI option in the selected entrypoint/imports")
        normalized[name] = flag
    return normalized


class TrainingBudget:
    def __init__(self, request, task):
        self.request, self.task = request, task
        self.spec = request.get("execution", {})
        self.steps = 0
        self.calls = 0
        self.accounted_calls = 0
        self.stage_steps = {}
        self.stage_epochs = {}
        self.completed_epochs = {}
        self.users = {}
        self.finalizations = []

    def exhaustion_reason(self, stage="train"):
        """Describe a reached training limit without interrupting native cleanup."""
        limit = self.limit(stage)
        if limit is not None and self.stage_steps.get(stage, 0) >= limit:
            return "max_optimizer_steps"
        maximum = self.spec.get("max_epochs")
        if maximum is not None and self.completed_epochs.get(stage, 0) >= maximum:
            return "max_epochs"
        return None

    def finalize(self, callback, stage="train", *, native_completed=False):
        """Finish a bounded run through its trainer's own evaluation/save path.

        Call this after a complete batch or epoch loop, before native checkpoint
        reload/export. It never performs training or creates substitute weights.
        A native save at the same boundary needs no duplicate evaluation.
        """
        reason = self.exhaustion_reason(stage)
        steps = self.stage_steps.get(stage, 0)
        if reason is None or not steps:
            return None
        identity = (stage, steps, self.stage_epochs.get(stage, 0))
        for prior in self.finalizations:
            if (prior["stage"], prior["stage_optimizer_steps"], prior["stage_epochs"]) == identity:
                if prior["status"] == "failed":
                    raise RuntimeError("Native training finalization previously failed")
                return prior
        receipt = {"stage": stage, "reason": reason, "optimizer_steps": self.steps,
                   "stage_optimizer_steps": steps, "stage_epochs": identity[2]}
        before = self.calls
        try:
            if not native_completed:
                callback()
            if self.calls != before:
                raise ValueError("Training finalization must not perform optimizer updates")
        except BaseException:
            receipt["status"] = "failed"
            self.finalizations.append(receipt)
            raise
        receipt["status"] = "native_completed" if native_completed else "completed"
        self.finalizations.append(receipt)
        return receipt

    def limit(self, stage):
        limit = self.spec.get("max_optimizer_steps")
        if limit is not None and self.task == "intsr" and stage in ("rec", "src"):
            if limit < 2:
                raise ValueError("IntSR's two training stages require at least two update cycles")
            return limit // 2 + (limit % 2 if stage == "src" else 0)
        return limit

    def available(self, stage):
        limit = self.limit(stage)
        return limit is None or self.stage_steps.get(stage, 0) < limit

    def batches(self, iterable, stage="train"):
        iterator = iter(iterable)
        while self.available(stage):
            try:
                item = next(iterator)
            except StopIteration:
                return
            before = self.calls
            try:
                yield item
            finally:
                if self.calls > before:
                    self.accounted_calls += self.calls - before
                    self.steps += 1
                    self.stage_steps[stage] = self.stage_steps.get(stage, 0) + 1

    def epochs(self, iterable, stage="train"):
        for item in iterable:
            maximum = self.spec.get("max_epochs")
            if not self.available(stage) or (maximum is not None and self.stage_epochs.get(stage, 0) >= maximum):
                return
            self.stage_epochs[stage] = self.stage_epochs.get(stage, 0) + 1
            yield item
            self.completed_epochs[stage] = self.completed_epochs.get(stage, 0) + 1

    def observe_users(self, dataset):
        if self.task not in ("hstu", "tiger"):
            return
        import numpy as np
        indices = None
        while hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
            current = np.asarray(dataset.indices, dtype=np.int64)
            indices = current if indices is None else current[indices]
            dataset = dataset.dataset
        store = getattr(dataset, "store", None)
        if store is None or not hasattr(store, "user_ids"):
            return
        users = np.asarray(store.user_ids)
        if self.task == "tiger" and hasattr(dataset, "references"):
            indices = np.unique([row for row, _ in dataset.references])
        actual = users if indices is None else users[indices]
        limit = self.spec.get("training_user_limit")
        expected = users if limit is None else users[:limit]
        if not np.array_equal(actual, expected):
            raise ValueError("Training population differs from the fixed prefix of user IDs")
        identity = hashlib.sha256(json.dumps(actual.tolist(), separators=(",", ":")).encode()).hexdigest()
        observed = {"training_user_count": len(actual), "training_users_sha256": identity}
        if self.users and self.users != observed:
            raise ValueError("Training used multiple inconsistent user populations")
        self.users = observed

    def summary(self):
        return {"request_sha256": self.request.get("sha256"), "optimizer_steps": self.steps,
                "optimizer_step_calls": self.calls, "stage_steps": self.stage_steps,
                "unaccounted_optimizer_step_calls": self.calls - self.accounted_calls,
                "stage_epochs": self.stage_epochs, "initialization": self.spec.get("initialization", "fresh"),
                "finalizations": self.finalizations,
                "step_counting": "complete update cycles, including all optimizers in the batch",
                **self.users}


_budget = None


def install_budget(request, task):
    global _budget
    _budget = TrainingBudget(request, task)
    return _budget


def batches(iterable, stage="train"):
    return _budget.batches(iterable, stage) if _budget else iterable


def epochs(iterable, stage="train"):
    return _budget.epochs(iterable, stage) if _budget else iterable


def budget_exhausted(stage="train"):
    return bool(_budget and _budget.exhaustion_reason(stage))


def finalize(callback, stage="train", *, native_completed=False):
    """Optional native trainer lifecycle binding; unbounded training is unchanged."""
    return _budget.finalize(callback, stage, native_completed=native_completed) if _budget else None


def record_updates(count):
    if _budget:
        if count == 0 and _budget.calls != _budget.accounted_calls:
            raise ValueError("Trainer reported zero update cycles after optimizer steps")
        _budget.steps += count
        _budget.stage_steps["train"] = _budget.steps
        _budget.accounted_calls = _budget.calls


def remaining_batches(configured, accumulation):
    """Limit native accumulation-aware trainers without cutting an update cycle."""
    if not _budget or _budget.spec.get("max_optimizer_steps") is None:
        return configured
    remaining = max(0, _budget.spec["max_optimizer_steps"] - _budget.steps) * accumulation
    return min(configured, remaining) if configured is not None else remaining


def _set_arg(args, flag, value):
    args = list(map(str, args))
    if flag in args:
        index = args.index(flag)
        if index + 1 >= len(args) or args[index + 1].startswith("--"):
            raise ValueError(f"Cannot override flag without a scalar value: {flag}")
        args[index + 1] = str(value)
    else:
        args.extend([flag, str(value)])
    return args


def launch_arguments(script, args):
    request = json.loads(os.environ["OPENRSE_EXECUTION"])
    spec = request["execution"]
    task = os.environ["OPENRSE_EXECUTION_TASK"]
    root = Path(os.environ["OPENRSE_CANDIDATE_ROOT"])
    if spec.get("entrypoint"):
        script = (root / spec["entrypoint"]).resolve()
        if not script.is_relative_to(root.resolve()) or not script.is_file():
            raise ValueError("Invalid execution entrypoint")
    if spec.get("initialization", "fresh") != "fresh":
        raise ValueError(f"{task} has no pretrained initialization contract")
    if spec.get("max_epochs") is not None and task != "rankmixer":
        args = _set_arg(args, "--epoch" if task == "intsr" else "--epochs", spec["max_epochs"])
    if spec.get("training_user_limit") is not None:
        if task not in ("hstu", "tiger"):
            raise ValueError(f"{task} cannot consume training_user_limit")
        args = _set_arg(args, "--max-users", spec["training_user_limit"])
    if task == "onetrans" and spec.get("max_optimizer_steps") is not None:
        args = _set_arg(args, "--max-global-steps", spec["max_optimizer_steps"])
        args = _set_arg(args, "--validate-every", spec["max_optimizer_steps"])
    if task == "onetrans" and spec.get("max_epochs") is not None:
        # Use the native epoch branch when an epoch cap was requested. Its
        # accumulation-aware run_epoch receives the remaining update budget.
        args = list(map(str, args))
        if "--max-global-steps" in args:
            index = args.index("--max-global-steps")
            del args[index:index + 2]
    parameters = spec.get("parameters", {})
    names = validate_parameters(parameters, parameter_contract(task), root,
                                Path(script).resolve().relative_to(root.resolve()).as_posix())
    if task == "rankmixer":
        # The task-local launcher validates and writes these to training.yaml.
        return script, args
    for name, value in parameters.items():
        args = _set_arg(args, names[name], value)
    return script, args
