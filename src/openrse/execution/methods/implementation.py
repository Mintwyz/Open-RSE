"""Execution implementation method implementations."""
from openrse.contracts import AgentTask, ImplementationResult
from openrse.execution.interfaces import ImplementationInput
from openrse.execution.interfaces import CandidateFailure
from openrse.execution.interfaces import execution_plan_context
from openrse.methods import MethodServices
from openrse.runtime.budget import call_context
from openrse.runtime.research_context import execution_context
from openrse.runtime.submission import DelegatedTaskError
from openrse.runtime.workspace import source_digest, clean_python_bytecode
from openrse.execution.methods.common import agent_limits, command_failure, safe_diagnostic, task_context


def _finish_source_intent(services, request, result):
    from openrse.execution.checks import verify_research

    return result.model_copy(update={"intent_checks": verify_research(services, request, "intent")})


class ImplementAndCheckMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: ImplementationInput) -> ImplementationResult:
        services, ctx, plan = self.services, request.ctx, request.plan
        scope = call_context.get().get("scope")
        checkpoint_key = f"implementation_checkpoint:{scope}" if scope else None
        needs_intent = ctx.scenario.source_mode == "source" and any(
            observation.kind == "intent" for observation in plan.details.observations)
        binding = {"workspace": str(request.workspace.resolve()), "experiment_id": plan.experiment_id}
        saved = services.store.get(checkpoint_key) if needs_intent and checkpoint_key else None
        if saved is not None:
            from openrse.workflow import InterruptedStepError
            result = ImplementationResult.model_validate(saved["output"])
            if (saved["binding"] != binding or not result.checks_passed
                    or result.code_version != source_digest(request.workspace)):
                raise InterruptedStepError("Previously checked implementation changed before intent could resume.")
            return _finish_source_intent(services, request, result)

        attempts = 1 if plan.kind == "baseline" or ctx.scenario.source_mode == "source" else services.config.max_execution_attempts
        last_failure = None
        feedback = request.retry_feedback
        for attempt in range(attempts):
            if plan.kind != "baseline" and not plan.probe_experiment_id:
                outcome = services.runner.run(AgentTask(
                    task_id=f"{plan.experiment_id}-implement-{request.attempt_number - 1 + attempt}", role="implementer",
                    goal=plan.details.implementation_task + (
                        " Repair the failed implementation using the logs." if feedback else ""),
                    workspace=request.workspace,
                    output_dir=request.directory / "agents" / f"implement-{attempt}",
                    **agent_limits(services, ctx.scenario, request=request),
                    context=execution_context(services, request, {"changes": plan.details.changes, "attempt_number": request.attempt_number,
                             "seed_workspace": "current workspace includes the previous attempt" if feedback else "parent",
                             "task": task_context(services, ctx.scenario),
                             "task_python": "python" if ctx.scenario.docker_source else ctx.scenario.python.replace("\\", "/"),
                             "constraints": list(dict.fromkeys([*ctx.scenario.constraints, *plan.constraints])),
                             "checks": plan.details.checks, "logs": str(request.directory),
                             "repository": request.repository.model_dump(mode="json"),
                             "research_goal": ctx.scenario.goal, "plan": execution_plan_context(plan),
                             "previous_failure": last_failure.diagnostics if last_failure else feedback,
                             "memories": [m.model_dump(mode="json") for m in ctx.memories]})))
                if outcome.status != "success":
                    last_failure = outcome
                    continue
                last_failure = None
            if ctx.scenario.source_mode == "source" and plan.kind != "baseline":
                parent = ctx.champion.artifacts.workspace if ctx.champion else ctx.scenario.repository
                try:
                    generated = clean_python_bytecode(request.workspace)
                    if generated:
                        services.store.add_event("generated_bytecode_cleaned", {
                            "experiment_id": plan.experiment_id, "files": generated})
                    services.adapter.validate_changes(parent, request.workspace)
                    if services.config.methods.build_plan == "mechanism_plan":
                        from openrse.proposal.methods.research_line import (
                            selected_mechanism, validate_mechanism_implementation,
                        )
                        candidate = selected_mechanism(services.store, plan)
                        if candidate is None and plan.kind == "formal":
                            raise ValueError("The formal RecRSI plan is missing its frozen program.")
                        if candidate:
                            validate_mechanism_implementation(candidate, parent, request.workspace)
                except (ValueError, FileNotFoundError) as exc:
                    raise CandidateFailure({"message": str(exc)}) from exc
            check = services.jobs.run(services.adapter.checks_command(ctx.scenario, request.workspace),
                                      request.directory / ("checks" if plan.kind == "baseline" else f"checks-{attempt}"))
            if check.returncode == 0 and not check.timed_out:
                result = ImplementationResult(checks_passed=True, check_log=str(check.log_path),
                    code_version=source_digest(request.workspace), attempts=attempt + 1)
                if needs_intent:
                    if checkpoint_key:
                        services.store.put_once(checkpoint_key, {
                            "binding": binding, "output": result.model_dump(mode="json")})
                    result = _finish_source_intent(services, request, result)
                return result
            feedback = safe_diagnostic(services, command_failure(CandidateFailure, "checks", check).diagnostic)
        if last_failure is not None:
            raise DelegatedTaskError(last_failure)
        raise CandidateFailure(feedback)


class IntentVerificationMethod:
    """Execute the candidate change and verify its requested behavior."""
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: ImplementationInput) -> ImplementationResult:
        if request.ctx.scenario.source_mode == "source":
            from openrse.execution.checks import verify_research
            result = ImplementAndCheckMethod(self.services)(request)
            return result if result.intent_checks else result.model_copy(update={"intent_checks": verify_research(self.services, request, "intent")})
        verify = getattr(self.services.adapter, "verify_intent", None)
        if verify is None:
            raise ValueError("Task lacks intent verification")
        result = ImplementAndCheckMethod(self.services)(request)
        try:
            evidence = verify(request)
        except ValueError as exc:
            raise CandidateFailure({"message": str(exc)}) from exc
        return result.model_copy(update={"intent_checks": [evidence]})
