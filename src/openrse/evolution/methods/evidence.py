"""Evolution evidence method implementations."""
from openrse.contracts import EvidenceBundle, ResearchFeedback
from openrse.evolution.interfaces import EvidenceInput
from openrse.methods import MethodServices


def result_reference(result):
    directory = result.artifacts.workspace.parent
    if result.attempts and result.attempts[-1].number > 1:
        directory = directory.parent.parent
    return str(directory / "result.json")


def research_check_summary(result):
    """Summarize existing receipts without rechecking or changing experiment validity."""
    evidence = result.attempts[-1].evidence if result.attempts else {}
    rows = [*evidence.get("implementation", {}).get("intent_checks", []),
            *evidence.get("training", {}).get("mechanism_checks", [])]
    # Analysis-only/custom result producers may carry their observations here.
    if result.analysis:
        rows.extend(item.model_dump(mode="json") for item in result.analysis.feedback
                    if item.kind in {"intent", "mechanism"})
    observations = {}
    for row in rows:
        values = row.get("values", {})
        if "status" not in values and "passed" not in values:
            continue
        status = values.get("status")
        if status not in {"passed", "failed", "error", "unavailable"}:
            status = "passed" if values.get("passed") is True else "failed" if values.get("passed") is False else "unverified"
        name, kind = values.get("name", "unnamed"), row.get("kind", "research")
        # The actual attempt receipt takes precedence over a later interpretation.
        observations.setdefault((kind, name), {"name": name, "kind": kind, "status": status,
            "criterion": values.get("criterion"), "evidence": row.get("evidence", []),
            "controls": [{"control": record.get("control"), "status": record.get("status") or (
                "passed" if record.get("passed") is True else "failed" if record.get("passed") is False else "unverified")}
                for record in values.get("records", [])]})
    return {"basic_checks_passed": result.checks_passed,
            "observations": list(observations.values()),
            "method_alignment": evidence.get("method_alignment"),
            "scope": "Basic checks do not certify research observations. Overall observation status takes "
                     "precedence over a passing candidate subrecord. Empty observations mean not assessed."}


class ResultFeedbackEvidence:
    """Select outcome feedback; the result is also the shared measurement envelope."""

    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        result = request.result
        values = {
            "experiment_id": result.experiment_id,
            "status": result.status,
            "checks_passed": result.checks_passed,
            "protocol_id": result.protocol_id,
            "metrics": dict(result.metrics),
            "check_summary": research_check_summary(result),
        }
        if result.analysis is not None:
            values["hypothesis_verdict"] = result.analysis.hypothesis_verdict
            values["analysis_summary"] = result.analysis.summary
            values["diagnostics"] = [f.model_dump(mode="json") for f in result.analysis.feedback if f.kind == "segments"]
        feedback = ResearchFeedback(
            kind="result",
            summary=f"Recorded experiment {result.experiment_id}: {result.status}.",
            evidence=[result_reference(result)],
            values=values,
        )
        return EvidenceBundle(result=result, result_feedback=[feedback])


class ProcessFeedbackEvidence:
    """Select bounded process feedback; carrying result does not select its feedback."""

    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        events = [
            event for event in self.store.events()
            if event["kind"] == "step"
            and event["details"].get("round_id") == request.ctx.round_id
            and event["details"].get("status") in {"failed", "skipped", "success"}
        ][-20:]
        process = []
        for event in events:
            details = event["details"]
            process.append(ResearchFeedback(
                kind="process",
                summary=f"{details.get('step', 'unknown')}: {details['status']}",
                evidence=[f"{self.store.path}#event-{event['sequence']}"],
                values={
                    "step": details.get("step"),
                    "status": details["status"],
                    "scope_id": details.get("details", {}).get("scope_id", request.ctx.round_id),
                    "error_type": details.get("details", {}).get("error_type"),
                    **({"agent_diagnostic": details["details"]["agent_diagnostic"]}
                       if details.get("details", {}).get("agent_diagnostic") is not None else {}),
                },
            ))
        for attempt in request.result.attempts:
            process.append(ResearchFeedback(kind="process", summary=f"{attempt.stage}: {attempt.outcome}",
                evidence=[str(attempt.workspace.parent / "attempt.json")],
                values={"attempt": attempt.number, "source": attempt.code_version, "stage": attempt.stage,
                        "outcome": attempt.outcome, "failure": attempt.evidence.get("failure"),
                        "repository": attempt.evidence.get("repository")}))
        summary = research_check_summary(request.result)
        for observation in summary["observations"]:
            process.append(ResearchFeedback(kind="process",
                summary=f"Research observation {observation['name']}: {observation['status']}",
                evidence=observation["evidence"] or [result_reference(request.result)],
                values={"source": "research_observation", **observation}))
        if summary["method_alignment"]:
            process.append(ResearchFeedback(kind="process", summary="Repository method-alignment assessment.",
                evidence=[result_reference(request.result)],
                values={"source": "method_alignment", **summary["method_alignment"]}))
        terminal = self.store.get(f"round:{request.ctx.round_id}:terminal")
        if terminal and terminal.get("state") == "no_viable_proposal":
            records = [{"reference": ref, "result": self.store.get(ref)}
                       for ref in terminal.get("evidence", [])]
            process.append(ResearchFeedback(kind="process", summary=terminal["reason"],
                evidence=terminal.get("evidence", []),
                values={"screening": terminal, "candidate_records": records}))
        return EvidenceBundle(result=request.result, process=process)


class DefaultEvidenceComposition:
    """Run the two independently selectable feedback methods and merge their fields."""

    def __init__(self, services: MethodServices):
        self.methods = (ResultFeedbackEvidence(services), ProcessFeedbackEvidence(services))

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        return combine_evidence(request, [method(request) for method in self.methods])


def combine_evidence(request: EvidenceInput, outputs: list[EvidenceBundle]) -> EvidenceBundle:
    for output in outputs:
        if output.result != request.result:
            raise ValueError("Evidence components must preserve the measured experiment result.")
    return EvidenceBundle(
        result=request.result,
        result_feedback=[feedback for output in outputs for feedback in output.result_feedback],
        process=[feedback for output in outputs for feedback in output.process],
    )


class GroupEvidence:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        bundle = DefaultEvidenceComposition(self.services)(request)
        group = self.services.store.get(f"recharness:group:{request.ctx.round_id}")
        if not group:
            raise ValueError("RecHarness reflection requires the complete measured group")
        bundle.result_feedback.append(ResearchFeedback(kind="result", summary="Shared-parent trial group",
            evidence=["result:" + row["result"]["experiment_id"] for row in group["trials"]], values=group))
        return bundle


def source_record(store, ctx, result):
    plan = store.get(f"execution_plan:{result.experiment_id}")
    if not plan or plan["protocol_id"] != result.protocol_id or plan["round_id"] != ctx.round_id:
        raise ValueError("VirtualMLE memory requires an attributed frozen plan")
    return {"experiment_id": result.experiment_id, "task_id": ctx.scenario.task_id,
        "protocol_id": result.protocol_id, "hypothesis": plan["proposal"]["hypothesis"],
        "change_object": plan["proposal"]["change_object"],
        "action": plan["proposal"]["action"], "execution": plan["details"]["execution"],
        "status": result.status, "checks_passed": result.checks_passed,
        "validation_metrics": dict(result.metrics), "error": result.error,
        "evidence": [f"execution_plan:{result.experiment_id}", f"result:{result.experiment_id}"]}
