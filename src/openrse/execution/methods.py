"""Default methods for execution; the flow depends only on typed steps."""

from pathlib import Path
from pydantic import Field, create_model, model_validator
from pydantic_core import PydanticCustomError
from typing import Literal
import json
import os
import re
from openrse.contracts import AgentTask, AgentTaskResult, ImplementationResult, ResearchFeedback, ResultAnalysis, TrainingResult
from openrse.execution.interfaces import AnalysisInput, EvaluationInput, ImplementationInput, RepositoryInput, TrainingInput
from openrse.execution.interfaces import BlockingEvidence, Feasibility, RequestedFeasibility, FrameworkFailure
from openrse.execution.interfaces import CandidateFailure
from openrse.execution.interfaces import execution_plan_context
from openrse.methods import MethodRegistry, MethodServices
from openrse.proposal.methods import planning_requirements
from openrse.runtime.llm import redact
from openrse.runtime.research_context import execution_context
from openrse.runtime.submission import DelegatedTaskError
from openrse.runtime.workspace import source_digest, file_digest, clean_python_bytecode


def task_context(services, scenario):
    provider = getattr(services.adapter, "agent_context", None)
    return provider(scenario) if callable(provider) else {}


def agent_limits(services, scenario, *, analyze=False, retry=False, needs_implementation=True, request=None):
    from openrse.runtime.budget import agent_limits as limits, completion_groups
    return {**limits(services.config, getattr(services.runner, "ledger", None),
                     analyze=analyze, retry=retry, needs_implementation=needs_implementation,
                     pending_groups=completion_groups(services.config, request) if request else (),
                     purpose="analysis" if analyze else "implementation"),
            "isolated": scenario.docker_source}


class AnalyzeRepositoryMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: RepositoryInput) -> AgentTaskResult:
        if request.plan.kind == "baseline":
            return AgentTaskResult(task_id=f"{request.plan.experiment_id}-analyze", status="success",
                                   summary="Unchanged baseline; no repository subagent required.")
        services, ctx, plan = self.services, request.ctx, request.plan
        if plan.probe_experiment_id:
            # ExecutionModule._probe_source has validated the measured source,
            # parent, protocol, artifacts and effective research parameters.
            raw = services.store.get("result:" + plan.probe_experiment_id)
            if (not raw or raw.get("status") != "success" or raw.get("kind") != "probe"
                    or source_digest(request.workspace) != plan.probe_code_version
                    or raw.get("code_version") != plan.probe_code_version):
                raise ValueError("Selected probe source is not a matching measured implementation")
            files = sorted(p.relative_to(request.workspace).as_posix()
                           for p in request.workspace.rglob("*")
                           if p.is_file() and p.suffix in {".py", ".json", ".yaml"}
                           and "__pycache__" not in p.parts)
            if not files:
                raise ValueError("Selected probe has no source evidence")
            issues = services.store.get("research_observation_issues:" + plan.probe_experiment_id, {})
            return AgentTaskResult(task_id=request.task_id, status="success",
                summary="Reused the validated source and execution evidence of the measured probe.",
                diagnostics={"calls": 0, "reused_probe": plan.probe_experiment_id},
                data={"files": files[:1], "artifacts": [], "probe_observation_issues": issues, "result": {
                    "decision": "ready", "summary": "Measured source reused; formal training will run independently.",
                    "evidence": files[:1], "blockers": [], "required_plan_changes": [],
                    "method_alignment": services.store.get("method_alignment:" + plan.probe_experiment_id, {}),
                    "observation_issues": {}}})
        from openrse.runtime.research_context import experiment_context
        purpose = experiment_context(services, ctx, plan.kind, plan.details.execution)
        response = (requested_feasibility(purpose, request.workspace, request.output_dir)
                    if ctx.scenario.source_mode == "source" else None)
        outcome = services.runner.run(AgentTask(task_id=request.task_id, role="repo_analyzer",
            goal=("Inspect the repository against the frozen plan and supplied experiment_purpose. "
                  "Return evidence-grounded execution feasibility and method alignment under the repository-analysis "
                  "role instructions. Preserve source and plan." + (
                  " Review the evidence from the interrupted analysis, check only the unresolved point and submit."
                  if request.previous_failure else "")),
            workspace=request.workspace, output_dir=request.output_dir,
            response_type=response,
            **agent_limits(services, ctx.scenario, analyze=True, retry=request.attempt_number > 1,
                           needs_implementation=not plan.probe_experiment_id, request=request),
            context=execution_context(services, request, {"proposal": plan.proposal.model_dump(mode="json"),
                     "previous_analysis_failure": request.previous_failure,
                     "required_feasibility_schema_in_data_result": response.model_json_schema() if response else None,
                     "experiment_purpose": purpose,
                     "method_requirements": planning_requirements(services.config.methods.build_plan),
                     "task": task_context(services, ctx.scenario),
                     "research_goal": ctx.scenario.goal, "plan": execution_plan_context(plan),
                     "task_python": "python" if ctx.scenario.docker_source else ctx.scenario.python.replace("\\", "/"),
                     "constraints": list(dict.fromkeys([*ctx.scenario.constraints, *plan.constraints])),
                     "memories": [m.model_dump(mode="json") for m in ctx.memories]})))
        if outcome.status == "success" and response is not None:
            # Custom runners must cross the same request-bound gate as native submission.
            response.model_validate(outcome.data.get("result"))
        return outcome


class ImplementAndCheckMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: ImplementationInput) -> ImplementationResult:
        services, ctx, plan = self.services, request.ctx, request.plan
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
                except (ValueError, FileNotFoundError) as exc:
                    raise CandidateFailure({"message": str(exc)}) from exc
            check = services.jobs.run(services.adapter.checks_command(ctx.scenario, request.workspace),
                                      request.directory / ("checks" if plan.kind == "baseline" else f"checks-{attempt}"))
            if check.returncode == 0 and not check.timed_out:
                result = ImplementationResult(checks_passed=True, check_log=str(check.log_path),
                    code_version=source_digest(request.workspace), attempts=attempt + 1)
                if ctx.scenario.source_mode == "source" and any(o.kind == "intent" for o in plan.details.observations):
                    from openrse.execution.checks import verify_research
                    result = result.model_copy(update={"intent_checks": verify_research(services, request, "intent")})
                return result
            feedback = safe_diagnostic(services, command_failure(CandidateFailure, "checks", check).diagnostic)
        if last_failure is not None:
            raise DelegatedTaskError(last_failure)
        raise CandidateFailure(feedback)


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


class EffectAnalysisMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        ctx, plan, metrics = request.ctx, request.plan, request.metrics
        parent_metrics = ctx.champion.metrics if ctx.champion and plan.kind != "baseline" else None
        previous = parent_metrics.get(ctx.scenario.metric) if parent_metrics else None
        delta = metrics[ctx.scenario.metric] - previous if previous is not None else None
        evidence = [f"experiment:{plan.experiment_id}"]
        effect = ResearchFeedback(kind="effect", summary="Observed validation effect under the scenario protocol.",
            evidence=evidence, values={"metrics": metrics, "parent_metrics": parent_metrics,
                "metric_delta": delta, "protocol_id": plan.protocol_id,
                "metric": ctx.scenario.metric, "direction": ctx.scenario.direction})
        return ResultAnalysis(summary=("Measured unchanged baseline." if plan.kind == "baseline"
                                       else "Measured validation effect."), feedback=[effect])


class HypothesisAnalysisMethod:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        ctx, plan, metrics = request.ctx, request.plan, request.metrics
        if plan.kind == "baseline":
            return ResultAnalysis(summary="Measured unchanged baseline.")
        parent_metrics = ctx.champion.metrics if ctx.champion else None
        previous = parent_metrics.get(ctx.scenario.metric) if parent_metrics else None
        delta = metrics[ctx.scenario.metric] - previous if previous is not None else None
        segments = None
        if request.artifacts and (request.artifacts.parent / "segments/receipt.json").is_file():
            # Revalidate the completed program's receipt before passing aggregate
            # evidence to interpretation. This never generates a second grouping.
            from openrse.execution.segments import diagnose_segments
            segments = diagnose_segments(self.services, request).model_dump(mode="json")
        analysis = self.services.reasoner.complete("analyze_result", {
            "round_id": ctx.round_id, "metrics": metrics,
            "metric_delta": delta, "execution_evidence": request.evidence or {},
            "parent_metrics": parent_metrics,
            "proposal": plan.proposal.model_dump(mode="json"),
            "segment_feedback": segments,
            "interpretation_instructions": "Interpret the measured overall effect and available fixed-group evidence separately. "
                "Missing subgroup evidence is inconclusive for that subgroup claim; it does not invalidate formal metrics. "
                "Do not infer a requested subgroup's effect from a different grouping or from overall improvement alone. "
                "Research checks with status failed, error or unavailable must retain those conclusions. "
                "An error or unavailable check does not support its mechanism claim and does not invalidate valid formal metrics.",
            "metric_direction": ctx.scenario.direction,
            "diagnostics": self.services.adapter.analysis_diagnostics(request.artifacts)
            if request.artifacts and hasattr(self.services.adapter, "analysis_diagnostics") else {}}, ResultAnalysis)
        hypothesis = ResearchFeedback(kind="hypothesis", summary=analysis.summary,
            evidence=[f"experiment:{plan.experiment_id}"],
            values={"hypothesis": plan.proposal.hypothesis, "verdict": analysis.hypothesis_verdict,
                    "analysis": analysis.summary})
        return analysis.model_copy(update={"feedback": [hypothesis, *[
            feedback for feedback in analysis.feedback if feedback.kind not in {"effect", "hypothesis"}]]})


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


class SegmentDiagnosticsMethod:
    """Compare protocol-defined population segments against the parent."""
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: AnalysisInput) -> ResultAnalysis:
        if request.ctx.scenario.source_mode == "source":
            from openrse.execution.segments import diagnose_segments
            feedback = diagnose_segments(self.services, request)
            return ResultAnalysis(summary=feedback.summary, feedback=[feedback])
        diagnose = getattr(self.services.adapter, "segments", None)
        if diagnose is None or request.artifacts is None:
            raise ValueError("Task lacks segment evaluation evidence")
        feedback = diagnose(request)
        return ResultAnalysis(summary=feedback.summary, feedback=[feedback])


def combine_analysis(request: AnalysisInput, outputs: list[ResultAnalysis]) -> ResultAnalysis:
    """Combine independent analyses without embedding any research technique."""
    if not outputs:
        raise ValueError("Analysis composition requires at least one method output.")
    verdicts = {output.hypothesis_verdict for output in outputs
                if output.hypothesis_verdict != "inconclusive"}
    verdict = next(iter(verdicts)) if len(verdicts) == 1 else "inconclusive"
    summaries = list(dict.fromkeys(output.summary for output in outputs if output.summary.strip()))
    return ResultAnalysis(summary="\n".join(summaries), hypothesis_verdict=verdict,
                          feedback=[feedback for output in outputs for feedback in output.feedback])


def register_methods(registry: MethodRegistry) -> MethodRegistry:
    for name, factory, description in (
        ("analyze_repository", AnalyzeRepositoryMethod, "Analyze repository with a bounded coding subagent."),
        ("implement_and_check", ImplementAndCheckMethod, "Implement the plan and repair failed checks."),
        ("run_training", RunTrainingMethod, "Run adapter training and retain its command log."),
    ):
        registry.register(name, "default", factory,
                          version="4" if name in {"analyze_repository", "implement_and_check"} else "1",
                          description=description)
    registry.register("evaluate", "fixed_protocol", FixedProtocolEvaluationMethod,
                      description="Run validation under the fixed scenario protocol through the task adapter.")
    registry.register_alias("evaluate", "default", "fixed_protocol", version="2",
                            description="Use the independent fixed-protocol evaluation method.")
    registry.register("analyze_result", "effect_analysis", EffectAnalysisMethod,
                      description="Calculate observed metric effect against the parent, without model interpretation.")
    registry.register("analyze_result", "hypothesis_analysis", HypothesisAnalysisMethod,
                      description="Interpret the measured evidence against the proposal hypothesis.")
    registry.set_combiner("analyze_result", combine_analysis)
    registry.register_composite("analyze_result", "default", ["effect_analysis", "hypothesis_analysis"],
                                version="2", description="Explicitly combine effect and hypothesis analysis instances.")
    for name, method_id, factory, description in (
        ("implement_and_check", "intent_verification", IntentVerificationMethod,
         "Verify that source changes implement the proposed research intent."),
        ("run_training", "mechanism_verification", MechanismVerificationMethod,
         "Verify activation of the proposed mechanism during training and prediction."),
        ("analyze_result", "segment_diagnostics", SegmentDiagnosticsMethod,
         "Diagnose task-specific user/item segments with segment evaluation evidence."),
    ):
        registry.register(name, method_id, factory, version="4" if method_id == "segment_diagnostics" else "3",
                          description=description)
    return registry


def _evidence_file(name, workspace, output_dir):
    """Resolve a proof under the submitted source/output roots, including guest aliases."""
    if not isinstance(name, str) or not name or len(name) > 1024 or "\x00" in name:
        return None
    name = re.sub(r":\d+(?:-\d+)?$", "", name).replace("\\", "/")
    workspace, output_dir = Path(workspace), Path(output_dir)
    if name.startswith("/workspace/"):
        candidates = [(workspace, name[len("/workspace/"):])]
    elif name.startswith("/submission/"):
        relative = name[len("/submission/"):]
        candidates = [(output_dir, relative), (output_dir / "submission", relative)]
    else:
        candidates = [(root, name) for root in (workspace, output_dir, output_dir / "submission")]
    for root, value in candidates:
        if ".." in Path(value).parts:
            continue
        path = Path(value) if Path(value).is_absolute() else root / value
        try:
            resolved, boundary = path.resolve(strict=True), root.resolve(strict=True)
            if not resolved.is_relative_to(boundary) or not path.is_file():
                continue
            # Do not follow a proof through a symbolic link or Windows junction.
            relative = path.absolute().relative_to(root.absolute())
            current = root
            for part in ("", *relative.parts):
                current = current / part
                info = current.lstat()
                if current.is_symlink() or getattr(info, "st_file_attributes", 0) & 1024:
                    break
            else:
                return resolved
        except (ValueError, OSError, RuntimeError):
            continue
    return None


def checked_alignment(method, report, workspace, output_dir):
    """Ground optional method feedback without adding an execution gate."""

    record = alignment_record(method, report.method_alignment)
    references, unresolved = {}, []
    for name in record["evidence"]:
        path = _evidence_file(name, workspace, output_dir)
        if path is None:
            unresolved.append(name)
        else:
            references[str(path)] = file_digest(path)
    if unresolved:
        record["status"] = "unverified"
        record["unresolved_evidence"] = unresolved
    record["verified_references"] = references
    return record


def requested_feasibility(packet, workspace, output_dir):
    """Bind new negative decisions to this experiment's hard constraints and proof files."""
    constraints = packet["hard_constraints"]
    fields = {}
    if constraints:
        fields["constraint_id"] = (Literal[tuple(constraints)],
            Field(description="Choose an experiment_purpose.hard_constraints ID; research gains and parent step counts are not hard constraints."))
    proof_type = create_model("BoundBlockingEvidence", __base__=BlockingEvidence, **fields)

    @model_validator(mode="after")
    def grounded_blockers(self):
        if self.decision == "ready":
            if self.blocking_evidence:
                raise PydanticCustomError("ready_with_blocking_evidence",
                    "ready must have no blocking_evidence; research limitations belong in observation_issues")
            return self
        if not self.blockers or {p.blocker_index for p in self.blocking_evidence} != set(range(len(self.blockers))):
            raise PydanticCustomError("unbound_execution_blocker",
                "Every blocker needs blocking_evidence with its zero-based blocker_index and an actual hard constraint. "
                "Comparison limitations and uncertain metric gains belong in observation_issues, not blockers.")
        for proof in self.blocking_evidence:
            constraint = constraints.get(proof.constraint_id)
            if constraint is None:
                raise PydanticCustomError("unknown_hard_constraint",
                    "Bind each blocker to an ID from experiment_purpose.hard_constraints")
            if proof.constraint_id.startswith("execution."):
                expected = json.dumps(constraint["value"], sort_keys=True, allow_nan=False)
                try:
                    actual = json.dumps(proof.requested_value, sort_keys=True, allow_nan=False)
                except (ValueError, TypeError):
                    actual = None
                if "requested_value" not in proof.model_fields_set or actual != expected:
                    raise PydanticCustomError("wrong_execution_constraint_value",
                        "requested_value must equal this experiment's hard constraint value. "
                        "A parent measurement is not the current execution requirement; an upper bound is not a minimum step count.")
            if any(_evidence_file(name, workspace, output_dir) is None for name in proof.evidence):
                raise PydanticCustomError("missing_blocker_evidence",
                    "Every blocking_evidence reference must be an existing file inside this workspace or delegated output directory. "
                    "Write a local reproducible check artifact for missing inputs or environment failures.")
        return self

    return create_model("ExperimentFeasibility", __base__=RequestedFeasibility,
        __validators__={"grounded_blockers": grounded_blockers},
        blocking_evidence=(list[proof_type], Field(default_factory=list,
            description="For infeasible/framework_error, bind every blocker_index to a hard constraint and existing proof files. "
                "For ready, use []. Keep scientific limitations in observation_issues.")))


def feasibility(result, required=False):
    data = result.data
    details = data.get("details") or {}
    report = data.get("result")
    if report is None:
        report = details.get("feasibility")
    if report is not None:
        # New typed handoffs are authoritative. A stale legacy annotation must
        # not override a validated ready decision or bypass blocker grounding.
        return Feasibility.model_validate(report)
    finding = details.get("blocking_finding")
    if finding:
        return Feasibility(decision="infeasible", summary=str(finding)[:3000],
                           evidence=data.get("references") or [str(result.trajectory or result.task_id)])
    if required:
        return Feasibility.model_validate(None)
    return None


def checked_references(result, report, workspace, output_dir):
    """Resolve submitted evidence under its declared root before accepting a blocking decision."""
    references = {}
    groups = ((workspace, result.data.get("files", [])), (output_dir, result.data.get("artifacts", [])),
              (workspace, report.evidence))
    for root, names in groups:
        for name in names:
            if not isinstance(name, str) or len(name) > 1024 or "\x00" in name:
                continue
            name = re.sub(r":\d+(?:-\d+)?$", "", name)
            if Path(name).is_absolute() or ".." in Path(name).parts or ":" in name:
                continue
            try:
                path = (root / name).resolve()
                valid = path.is_relative_to(root.resolve()) and path.is_file() and not (root / name).is_symlink()
            except (ValueError, OSError):
                continue
            if valid:
                references[str(path)] = file_digest(path)
    for proof in report.blocking_evidence:
        for name in proof.evidence:
            path = _evidence_file(name, workspace, output_dir)
            if path is None:
                raise ValueError("Bound blocking evidence is missing or outside the submitted roots.")
            references[str(path)] = file_digest(path)
    if not references:
        raise ValueError("Repository decision lacks a verifiable source file or local check artifact.")
    return references


def check_job(services, scenario, stage, result):
    if result.returncode == 0 and not result.timed_out:
        return
    # The trusted source supervisor reserves EX_DATAERR for candidate failures.
    # Unknown exits and lost supervisors carry no evidence that a code edit can help.
    typed = scenario.source_mode == "source" and getattr(services.adapter, "trusted_failure_codes", False)
    failure = FrameworkFailure if typed and (result.returncode != 65 or result.timed_out) else CandidateFailure
    raise command_failure(failure, stage, result)


def safe_diagnostic(services, diagnostic):
    model = services.config.model
    secrets = tuple(os.environ.get(name, "") for name in (model.api_key_env, model.api_base_env))
    return redact(diagnostic, secrets)


def alignment_record(method, assessment=None):
    """Keep an optional Agent assessment separate from measured behavioral validation."""
    assessment = assessment if isinstance(assessment, dict) else {}
    status = assessment.get("status", "unverified")
    evidence = assessment.get("evidence", [])
    if not isinstance(status, str) or status not in {"consistent", "mismatch", "unverified"}:
        status = "unverified"
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        evidence = []
    evidence = [item for item in evidence if item.strip()]
    if not evidence:
        status = "unverified"
    return {"method": planning_requirements(method)["method"], "status": status,
            "summary": str(assessment.get("summary", "Method alignment was not established.")),
            "evidence": evidence, "evidence_level": "repository_assessment_not_behavior_verification"}


def command_failure(failure, stage, outcome):
    path = Path(outcome.log_path)
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 5000))
        excerpt = handle.read().decode("utf-8", errors="replace")
    return failure({"message": f"{stage} failed", "exit_code": outcome.returncode,
                "timed_out": outcome.timed_out, "log": str(path), "excerpt": excerpt,
                "receipt": str(path.parent / "receipt.json")})
