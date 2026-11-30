"""Execution evaluation method implementations."""
from openrse.execution.interfaces import EvaluationInput
from openrse.methods import MethodServices
from openrse.execution.methods.common import check_job


class FixedProtocolEvaluationMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: EvaluationInput) -> dict[str, float]:
        adapter = self.services.adapter
        if request.plan.details.parent_ranking_control is None:
            command = adapter.validation_command(request.ctx.scenario, request.workspace, request.artifacts)
        else:
            command = adapter.parent_control_validation_command(request)
        result = self.services.jobs.run(command, request.directory / "validation")
        check_job(self.services, request.ctx.scenario, "Validation", result)
        metrics = self.services.adapter.read_evaluation(request.artifacts)
        verify = getattr(adapter, "verify_observation_receipts", None)
        if callable(verify):
            verify(request)
        return metrics
