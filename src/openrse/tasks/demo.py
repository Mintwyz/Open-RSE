"""Deterministic fake research decisions + real CPU training/evaluation."""
import json
import math
from pathlib import Path

from openrse.contracts import CommandSpec, ExperimentPlan, ScenarioSpec
from openrse.runtime.context import source_snapshot


class DemoTaskAdapter:
    def required_artifacts(self) -> list[str]:
        return ["checkpoint.json", "predictions.json"]

    def validate_changes(self, parent: Path, workspace: Path) -> None:
        before_files, after_files = source_snapshot(parent), source_snapshot(workspace)
        if before_files.keys() != after_files.keys():
            raise ValueError("Demo constraint: do not add or remove source files.")
        if any(before_files[name] != after_files[name] for name in before_files if name != "model.json"):
            raise ValueError("Demo constraint: only model.json may change.")
        for name in ("train.py", "predict.py"):
            if (parent / name).read_bytes() != (workspace / name).read_bytes():
                raise ValueError("Demo constraint: only model.json:learning_rate may change.")
        before = json.loads((parent / "model.json").read_text())
        after = json.loads((workspace / "model.json").read_text())
        if after.keys() != before.keys() or after.get("iterations") != before.get("iterations"):
            raise ValueError("Demo constraint: preserve model config fields and iterations.")
        rate = after.get("learning_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")

    def inspect(self, scenario: ScenarioSpec) -> dict:
        for name in ("model.json", "train.py", "predict.py"):
            if not (scenario.repository / name).is_file():
                raise ValueError(f"Missing demo task file: {name}")
        if (scenario.metric, scenario.direction) != ("mse", "min"):
            raise ValueError("Demo adapter requires metric=mse, direction=min.")
        return {"task": scenario.task_id, "description": "CPU regression workflow demo; not a recommendation benchmark"}

    def checks_command(self, scenario: ScenarioSpec, workspace: Path) -> CommandSpec:
        return CommandSpec(argv=[scenario.python, "-m", "compileall", "-q", str(workspace)],
                           cwd=workspace, timeout_seconds=scenario.command_timeout)

    def training_command(self, scenario: ScenarioSpec, plan: ExperimentPlan,
                         workspace: Path, artifacts: Path) -> CommandSpec:
        return CommandSpec(argv=[scenario.python, str(workspace / "train.py"), "--checkpoint",
                                 str(artifacts / "checkpoint.json")], cwd=workspace,
                           timeout_seconds=scenario.command_timeout)

    def validation_command(self, scenario: ScenarioSpec, workspace: Path, artifacts: Path) -> CommandSpec:
        return CommandSpec(argv=[scenario.python, str(workspace / "predict.py"), "--checkpoint",
                                 str(artifacts / "checkpoint.json"), "--predictions",
                                 str(artifacts / "predictions.json")], cwd=workspace,
                           timeout_seconds=scenario.command_timeout)

    def read_evaluation(self, artifacts: Path) -> dict[str, float]:
        # Metric calculation lives outside the mutable task workspace.
        predictions = json.loads((artifacts / "predictions.json").read_text())
        xs = [i / 10 + 0.05 for i in range(-10, 10)]
        if not isinstance(predictions, list) or len(predictions) != len(xs):
            raise ValueError("Validation predictions must contain exactly 20 values.")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in predictions):
            raise ValueError("Validation predictions must be finite numbers.")
        return {"mse": sum((p - (2 * x + 1)) ** 2 for p, x in zip(predictions, xs)) / len(xs)}


class DemoReasoner:
    """Scripted decisions for tests. Never presented as model research output."""
    def __init__(self, ledger):
        self.ledger = ledger

    def complete(self, task: str, payload: dict, response_type):
        self.ledger.check()
        self.ledger.record_call(0.0)
        round_number = int(payload.get("round_id", "001"))
        if task == "task_diagnostics":
            data = {"interpretation": "Scripted diagnostic fixture: supplied facts are forwarded without an independent Agent diagnosis.",
                    "hypotheses": [], "missing_evidence": ["Live source diagnosis is not exercised by this scripted backend."],
                    "evidence": [source["source"] for source in payload["observed"]["sources"][:1]]}
        elif task == "generate_proposals":
            data = {"proposals": [
                {"proposal_id": f"p{i}", "hypothesis": f"Increase learning rate (scripted candidate {i})",
                 "change_object": "model.json:learning_rate", "evidence": ["demo training configuration"],
                 "expected_impact": "Lower validation MSE (unmeasured prediction)",
                 "verification": "Run training, then measure validation MSE"}
                for i in range(1, payload["count"] + 1)]}
        elif task == "select_proposal":
            data = {"proposal_id": payload["proposals"][0]["proposal_id"], "rationale": "Scripted demo selection"}
        elif task == "build_plan":
            data = {"implementation_task": "Increase learning_rate in model.json; preserve other files.",
                    "changes": {"learning_rate": min(0.08 * round_number, 0.4)},
                    "checks": ["Python syntax check", "Real CPU training and validation"]}
        elif task == "analyze_result":
            delta = payload.get("metric_delta")
            data = {"summary": f"Scripted analysis of measured metric delta: {delta}",
                    "hypothesis_verdict": "supported" if delta is not None and delta < 0 else "inconclusive"}
        elif task == "distill_experience":
            data = {"fact": f"Measured experiment: {payload['result']['experiment_id']}",
                    "interpretation": "One run only; effect may depend on the task.",
                    "recommendation": "Use measured validation results when selecting learning rates.",
                    "conditions": "This toy regression task and training budget only."}
        else:
            raise ValueError(f"Unknown scripted reasoning task: {task}")
        return response_type.model_validate(data)

