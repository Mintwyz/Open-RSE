"""Required execution steps and invariants shared by every registered method."""
from pathlib import Path
from typing import Annotated

from pydantic import Field

from openrse.contracts import (AgentTaskResult, ImplementationResult,
                               ResultAnalysis, TrainingResult)
from openrse.execution.interfaces import CandidateFailure
from openrse.execution.interfaces import (AnalysisInput, EvaluationInput,
                                          ImplementationInput, RepositoryInput,
                                          TrainingInput)
from openrse.methods import WorkflowStep
from openrse.runtime.workspace import source_digest
from openrse.runtime.submission import DelegatedTaskError


def validate_protocol(request) -> None:
    if request.plan.round_id != request.ctx.round_id:
        raise ValueError("Experiment round must match its research context.")
    if request.plan.protocol_id != request.ctx.scenario.protocol_id:
        raise ValueError("Experiment protocol must match its scenario.")


def validate_required_artifacts(adapter, artifacts: Path) -> None:
    """Adapters own their output contract; execution has no task-name branches."""
    required = getattr(adapter, "required_artifacts", None)
    if required is None:
        raise TypeError("Task adapters must declare required_artifacts(), even when the list is empty.")
    root = artifacts.resolve()
    for name in required():
        relative = Path(name)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError("Required artifact names must be relative paths.")
        path = root / relative
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError("A required experiment artifact is missing or unsafe.")


class AnalyzeRepositoryStep(WorkflowStep[RepositoryInput, AgentTaskResult]):
    name = "analyze_repository"
    input_type = RepositoryInput
    output_type = AgentTaskResult

    def validate_result(self, request: RepositoryInput, result: AgentTaskResult) -> None:
        validate_protocol(request)
        if result.status != "success":
            raise DelegatedTaskError(result)
        if result.task_id != request.task_id:
            raise ValueError("Repository analysis belongs to another experiment.")


class ImplementAndCheckStep(WorkflowStep[ImplementationInput, ImplementationResult]):
    name = "implement_and_check"
    input_type = ImplementationInput
    output_type = ImplementationResult

    def validate_result(self, request: ImplementationInput, result: ImplementationResult) -> None:
        validate_protocol(request)
        if request.repository.status != "success" or not result.checks_passed:
            raise ValueError("Implementation must pass repository analysis and checks.")
        if result.attempts < 1:
            raise ValueError("Implementation must report at least one check attempt.")
        if not result.code_version or result.code_version != source_digest(request.workspace):
            raise ValueError("Implementation source does not match its recorded code version.")
        if result.check_log and not Path(result.check_log).is_file():
            raise ValueError("Implementation check log must exist when provided.")
        if request.plan.kind == "baseline":
            if result.code_version != source_digest(request.ctx.scenario.repository):
                raise ValueError("Baseline must preserve the original source.")
        else:
            validate_changes = getattr(self.services.adapter, "validate_changes", None)
            if validate_changes is not None:
                parent = (request.ctx.champion.artifacts.workspace if request.ctx.champion
                          else request.ctx.scenario.repository)
                try:
                    validate_changes(parent, request.workspace)
                except ValueError as exc:
                    if request.ctx.scenario.source_mode == "source":
                        raise CandidateFailure({"message": str(exc)}) from exc
                    raise


class RunTrainingStep(WorkflowStep[TrainingInput, TrainingResult]):
    name = "run_training"
    input_type = TrainingInput
    output_type = TrainingResult

    def validate_result(self, request: TrainingInput, result: TrainingResult) -> None:
        validate_protocol(request)
        if not result.log or not Path(result.log).is_file():
            raise ValueError("Training must provide an existing execution log.")


class EvaluateStep(WorkflowStep[EvaluationInput, dict[str, float]]):
    name = "evaluate"
    input_type = EvaluationInput
    # Strict float accepts ordinary integers but rejects booleans and numeric strings.
    output_type = dict[str, Annotated[float, Field(strict=True, allow_inf_nan=False)]]

    def validate_result(self, request: EvaluationInput, result: dict[str, float]) -> None:
        validate_protocol(request)
        if request.ctx.scenario.metric not in result:
            raise ValueError("Evaluation must include the scenario's primary metric.")
        validate_required_artifacts(self.services.adapter, request.artifacts)


class AnalyzeResultStep(WorkflowStep[AnalysisInput, ResultAnalysis]):
    name = "analyze_result"
    input_type = AnalysisInput
    output_type = ResultAnalysis

    def validate_result(self, request: AnalysisInput, result: ResultAnalysis) -> None:
        validate_protocol(request)
        if not result.summary.strip():
            raise ValueError("Result analysis must provide a nonempty summary.")

