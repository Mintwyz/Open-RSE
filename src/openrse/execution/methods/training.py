"""Execution training method implementations."""
from pathlib import Path
import json
from openrse.contracts import TrainingResult
from openrse.execution.interfaces import TrainingInput
from openrse.execution.interfaces import CandidateFailure
from openrse.methods import MethodServices
from openrse.runtime.workspace import source_digest, file_digest
from openrse.execution.methods.common import check_job


class RunTrainingMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: TrainingInput) -> TrainingResult:
        from openrse.workflow import InterruptedStepError, write_json
        services = self.services
        command = services.adapter.training_command(request.ctx.scenario, request.plan, request.workspace, request.artifacts)
        if request.ctx.scenario.source_mode != "source":
            result = services.jobs.run(command, request.directory / "training")
            check_job(services, request.ctx.scenario, "Training", result)
            return TrainingResult(log=str(result.log_path))
        parent = request.ctx.champion.artifacts.workspace if request.ctx.champion else request.ctx.scenario.repository
        identity = {"plan": request.plan.model_dump(mode="json"), "candidate": source_digest(request.workspace),
                    "parent": source_digest(parent), "command": command.model_dump(mode="json"),
                    "runtime": services.store.get("runtime_manifest"),
                    "implementation": file_digest(Path(__file__)), "task_python": request.ctx.scenario.python}
        key = "training_commit:" + request.plan.experiment_id + ":" + request.directory.relative_to(request.ctx.run_dir).as_posix()
        saved = services.store.get(key)
        commit_path = request.directory / "training.commit.json"
        if saved:
            services.jobs.ledger.check()
            if saved["identity"] != identity:
                raise InterruptedStepError("Training commit identity changed; refusing reuse or silent retraining")
            for name, digest in saved["artifacts"].items():
                path = request.artifacts / name
                if (not path.resolve().is_relative_to(request.artifacts.resolve()) or path.is_symlink()
                        or not path.is_file() or file_digest(path) != digest):
                    raise InterruptedStepError("Committed training artifacts changed; refusing silent retraining")
            for name, digest in saved["command_evidence"].items():
                path = request.directory / "training" / name
                if not path.is_file() or file_digest(path) != digest:
                    raise InterruptedStepError("Training command evidence changed")
            output = TrainingResult(log=saved["log"])
        else:
            result = services.jobs.run(command, request.directory / "training")
            check_job(services, request.ctx.scenario, "Training", result)
            if identity["candidate"] != source_digest(request.workspace) or identity["parent"] != source_digest(parent):
                raise InterruptedStepError("Source changed during training; refusing training commit")
            # The adapter owns its checkpoint contract; prediction/truth files are
            # produced later and cannot be required at this boundary.
            required = services.adapter.required_artifacts()
            for name in required:
                if Path(name).suffix in {".pt", ".pth", ".ckpt", ".safetensors"} or Path(name).stem == "checkpoint" or name == "training.json":
                    if not (request.artifacts / name).is_file():
                        raise InterruptedStepError("Training succeeded without its declared checkpoint/receipt")
            artifacts = {}
            for path in request.artifacts.rglob("*"):
                if path.is_symlink() or not path.resolve().is_relative_to(request.artifacts.resolve()):
                    raise InterruptedStepError("Unsafe training artifact")
                if path.is_file():
                    artifacts[path.relative_to(request.artifacts).as_posix()] = file_digest(path)
            receipt = request.directory / "training" / "receipt.json"
            if not receipt.is_file() or json.loads(receipt.read_text(encoding="utf-8")).get("status") != "success":
                raise InterruptedStepError("Training success lacks a durable successful command receipt")
            saved = {"version": 1, "identity": identity, "artifacts": artifacts,
                     "log": str(result.log_path), "status": "training_complete_checks_pending",
                     "command_evidence": {p.name: file_digest(p) for p in (receipt, Path(result.log_path))}}
            if (request.artifacts / "training.json").is_file():
                training = json.loads((request.artifacts / "training.json").read_text(encoding="utf-8"))
                saved["execution_observed"] = training.get("execution", {})
            services.store.put_once(key, saved)
            output = TrainingResult(log=str(result.log_path))
        write_json(commit_path, saved)
        if request.ctx.scenario.source_mode == "source" and any(o.kind == "mechanism" for o in request.plan.details.observations):
            from openrse.execution.checks import verify_research
            output = output.model_copy(update={"mechanism_checks": verify_research(self.services, request, "mechanism")})
        return output


class MechanismVerificationMethod:
    """Run training and inspect the resulting mechanism measurements."""
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: TrainingInput) -> TrainingResult:
        if request.ctx.scenario.source_mode == "source":
            from openrse.execution.checks import verify_research
            result = RunTrainingMethod(self.services)(request)
            return result if result.mechanism_checks else result.model_copy(update={"mechanism_checks": verify_research(self.services, request, "mechanism")})
        verify = getattr(self.services.adapter, "verify_mechanism", None)
        if verify is None:
            raise ValueError("Task lacks mechanism measurements")
        result = RunTrainingMethod(self.services)(request)
        try:
            evidence = verify(request)
        except ValueError as exc:
            raise CandidateFailure({"message": str(exc)}) from exc
        return result.model_copy(update={"mechanism_checks": [evidence]})
