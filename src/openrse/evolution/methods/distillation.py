"""Evolution distillation method implementations."""
from typing import Literal
from pydantic import Field, create_model
from openrse.contracts import DistilledExperience, MemoryDraft, ResearchInsight
from openrse.evolution.interfaces import DistillInput
from openrse.methods import MethodServices
from openrse.methods import method_prompt
from openrse.evolution.methods.evidence import research_check_summary, result_reference, source_record
from openrse.research_state.virtualmle import TRAJECTORY, CognitionRule, CognitionSummary, TrialReflection


class FactsOnlyDistiller:
    """Retain measurements without adding interpretations or recommendations."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: DistillInput) -> DistilledExperience:
        result = request.evidence.result
        return DistilledExperience(insights=[ResearchInsight(
            kind="experiment_facts",
            content={
                "experiment_id": result.experiment_id,
                "status": result.status,
                "checks_passed": result.checks_passed,
                "protocol_id": result.protocol_id,
                "metrics": dict(result.metrics),
                "check_summary": research_check_summary(result),
            },
            evidence=[result_reference(result)],
            conditions=f"Task {request.ctx.scenario.task_id}; protocol {result.protocol_id}.",
        )])


class ReflectiveSummaryDistiller:
    def __init__(self, services: MethodServices):
        self.reasoner = services.reasoner

    def __call__(self, request: DistillInput) -> DistilledExperience:
        draft = self.reasoner.complete(
            "distill_experience", {**request.evidence.model_dump(mode="json"),
                "check_summary": research_check_summary(request.evidence.result),
                **method_prompt("reflective_summary"), "goal": request.ctx.scenario.goal}, MemoryDraft
        )
        return DistilledExperience(memories=[draft])


class ReusableMethodsDistiller:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: DistillInput) -> DistilledExperience:
        insight = self.services.reasoner.complete("reusable_methods", {
            "evidence": request.evidence.model_dump(mode="json"),
            "check_summary": research_check_summary(request.evidence.result),
            "instruction":"Give an applicable procedure, counterexample and preconditions. "
                "Separate measurements from tentative recommendations. Include procedure, counterexample and "
                "verification in content; do not claim a method transfers without checking its conditions. "
                "Preserve overall observation status, even if the candidate subrecord passed. "
                "Never certify an old experiment by changing a frozen criterion (e.g. peak instead of first-step lr). "
                "A better criterion is a proposed new plan/check version; keep the old observation unresolved. "
                "Describe applicability and validation of that future version separately from measured facts.",
        }, ResearchInsight)
        result = request.evidence.result
        if not insight.conditions or not insight.content.get("procedure"):
            raise ValueError("Reusable method needs conditions and a procedure")
        if request.ctx.scenario.source_mode == "source" and not all(
            insight.content.get(key) for key in ("counterexample", "verification")
        ):
            raise ValueError("Reusable source methods require a counterexample and observable verification")
        return DistilledExperience(insights=[insight.model_copy(update={"kind":"reusable_method",
            "evidence":[result_reference(result)]})])


def combine_experience(request: DistillInput, outputs: list[DistilledExperience]) -> DistilledExperience:
    return DistilledExperience(
        memories=[memory for output in outputs for memory in output.memories],
        insights=[insight for output in outputs for insight in output.insights],
    )


def reflection_response(evidence):
    return create_model("GroundedTrialReflection", __base__=TrialReflection,
        evidence=(list[Literal[tuple(sorted(evidence))]], Field(min_length=1)))


def cognition_response(task, protocol, backbone, tags, evidence):
    """Bind provenance, applicability and evidence before any memory is published."""
    fields = {}
    if tags:
        rule = create_model("GroundedCognitionRule", __base__=CognitionRule,
            conditions=(list[Literal[tuple(tags)]], Field(min_length=1,
                description="Choose supplied context tags exactly; put additional caveats in the statement.")),
            evidence=(list[Literal[tuple(sorted(evidence))]], Field(min_length=1,
                description="Choose supplied evidence IDs exactly, without adding explanatory text.")))
        fields["rules"] = (list[rule], Field(default_factory=list))
    else:
        fields["rules"] = (list[CognitionRule], Field(default_factory=list, max_length=0))
    return create_model("GroundedCognitionSummary", __base__=CognitionSummary,
        source_task=(Literal[task], task), source_protocol=(Literal[protocol], protocol),
        backbone=(Literal[backbone], backbone), **fields)


class ReflectionDistiller:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        ctx, result = request.ctx, request.evidence.result
        store, config = self.services.store, self.services.config.virtualmle
        record = source_record(store, ctx, result)
        history = list(store.get(TRAJECTORY, {}).values())
        allowed = set(record["evidence"])
        reflection = self.services.reasoner.complete("virtualmle_reflection", {
            "trial": record, "previous_trials": history[-config.short_window:],
            "evidence": request.evidence.model_dump(mode="json"),
            "instruction": "Reflect on the observed change, result and plausible mechanism. Distinguish "
                "measurements from causal hypotheses; record limitations, failed directions and a next action. "
                "Use only the supplied current trial evidence IDs. Never use test metrics."}, reflection_response(allowed))
        if not set(reflection.evidence).issubset(allowed):
            raise ValueError("Reflection cites evidence outside its measured trial")
        record["reflection"] = reflection.model_dump(mode="json")
        insights = [ResearchInsight(kind="virtualmle_trial", content=record,
                    evidence=record["evidence"], conditions=f"Task {ctx.scenario.task_id}; {result.protocol_id}")]
        if int(ctx.round_id) == self.services.config.budget.max_rounds:
            trajectory = [*history, record]
            allowed = {ref for row in trajectory for ref in row["evidence"]}
            summary = self.services.reasoner.complete("virtualmle_cognition", {
                "trajectory": trajectory, "source_task": ctx.scenario.task_id,
                "source_protocol": ctx.scenario.protocol_id, "backbone": config.backbone,
                "context_tags": config.context_tags,
                "instruction": "Distill the completed session into conditional tuning heuristics. "
                    "Every rule needs evidence from this trajectory, an applicability tag subset of context_tags, "
                    "and a counterexample or limitation. These are tentative priors requiring validation on a new "
                    "dataset. Do not transfer numeric validation scores as target-task results. Return no rules "
                    "if the session contains insufficient evidence. Preserve source_task, source_protocol and backbone."},
                cognition_response(ctx.scenario.task_id, ctx.scenario.protocol_id, config.backbone,
                    config.context_tags, allowed))
            if (summary.source_task, summary.source_protocol, summary.backbone) != (
                    ctx.scenario.task_id, ctx.scenario.protocol_id, config.backbone):
                raise ValueError("Cognition summary changed its source provenance")
            for rule in summary.rules:
                if not set(rule.evidence).issubset(allowed) or not set(rule.conditions).issubset(config.context_tags):
                    raise ValueError("Cognition rule has unsupported evidence or applicability")
            insights.append(ResearchInsight(kind="virtualmle_cognition", content=summary.model_dump(mode="json"),
                evidence=sorted(allowed), conditions="Conditional prior; validate again on the target dataset."))
        return DistilledExperience(insights=insights)
