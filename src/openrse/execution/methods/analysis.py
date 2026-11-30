"""Execution analysis method implementations."""
from openrse.contracts import ResearchFeedback, ResultAnalysis
from openrse.execution.interfaces import AnalysisInput
from openrse.methods import MethodServices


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
            from openrse.execution.methods.segments import diagnose_segments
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
