"""RecRSI's proposal, ranking trial and memory steps on the HSTU task."""

import json

from pydantic import model_validator

from openrse.contracts import (
    DistilledExperience, ExecutionSpec, ExperimentPlan, MemoryDraft, PlanDetails,
    ProposalBatch, ProposalSpec, ResultAnalysis,
)
from openrse.execution.interfaces import FrameworkFailure
from openrse.execution.methods.analysis import EffectAnalysisMethod
from openrse.proposal.interfaces import complete, proposal_response
from openrse.proposal.methods.selection import ProbeScreeningSelector, ProbeSelectionError
from openrse.runtime.budget import BudgetExceeded
from openrse.tasks.autorse.execution import read_request, resolve_execution_spec


def register_methods(registry):
    registry.register("generate_proposals", "recrsi_batch", RankingProposalGenerator,
                      description="Direct reasoning on HSTU probe diagnostics and prior trials.")
    registry.register("select_proposal", "recrsi_ranking_trials", RankingTrialSelector,
                      description="Equal-step HSTU trials of the parent and each candidate, ranked by probe NDCG@10.")
    registry.register("analyze_result", "recrsi_ranking_effect", RankingTrialAnalysis,
                      description="Record the ranking outcome without comparing probe and select scores.")
    registry.register("distill_experience", "recrsi_trial_memory", RankingTrialMemory,
                      description="Remember proposed edits, probe ranking results and promotion decisions.")


def validate_config(config):
    if (config.scenario.adapter != "hstu" or config.scenario.execution.validation_split != "probe_select"
            or config.probe_selection != "implementation"):
        raise ValueError("RecRSI requires HSTU probe/select evaluation and measured implementation reuse")
    resolve_execution_spec(config.scenario, "probe")


def diagnostics(result):
    if not result or not (path := result.artifacts.files.get("training")):
        return {}
    observed = json.loads(path.read_text(encoding="utf-8")).get("observed", {})
    return {key: observed[key] for key in ("probe_validation", "probe_users") if key in observed}


class RankingProposalGenerator:
    def __init__(self, services):
        self.reasoner = services.reasoner

    def __call__(self, request):
        ctx = request.ctx
        parent = ctx.champion.artifacts.workspace
        response = proposal_response(request.count, source=True)

        class DiverseBatch(response):
            @model_validator(mode="after")
            def check_components(self):
                components = {" ".join(proposal.change_object.casefold().split()) for proposal in self.proposals}
                if len(components) != len(self.proposals):
                    raise ValueError("Use a different training recipe component for each candidate")
                return self

        return complete(self.reasoner, "generate_proposals", {
            "goal": ctx.scenario.goal,
            "count": request.count,
            "scope": request.scope.model_dump(mode="json"),
            "probe_diagnosis": diagnostics(ctx.champion),
            "trial_memory": [memory.fact for memory in ctx.memories[-5:]
                             if memory.interpretation == "Probe rankings and the observed promotion decision."],
            "source": {name: (parent / name).read_text(encoding="utf-8")[:12000]
                       for name in ("train.py", "model.py", "model.json")},
            "proposal_instructions": (
                "Choose distinct training recipe components such as architecture, optimizer, objective or sampling. "
                "Use change_object for the component. Ground each hypothesis in the probe evidence and name a "
                "ranking group and verifiable outcome in verification. Leave action empty for source edits. "
                "Keep data, evaluation, training budget and the train/inference interfaces fixed."
            ),
        }, DiverseBatch, ProposalBatch)


class RankingTrialSelector(ProbeScreeningSelector):
    def _measure(self, request, scored, evidence, measurements):
        ctx = request.ctx
        identifier = f"probe-{ctx.round_id}-parent"
        parent = ctx.champion
        parent_execution = read_request(parent.artifacts.files["execution"])["execution"]
        plan = ExperimentPlan(experiment_id=identifier, round_id=ctx.round_id, kind="probe",
            parent_id=parent.experiment_id, protocol_id=ctx.scenario.protocol_id, reference_probe=True,
            proposal=ProposalSpec(proposal_id="parent-reference", hypothesis="Measure the unchanged parent recipe",
                change_object="parent", expected_impact="Reference ranking", verification="Fixed probe ranking"),
            details=PlanDetails(implementation_task="Train the unchanged parent from scratch",
                                execution=ExecutionSpec(parameters=parent_execution["parameters"])))
        result = self.services.run_experiment(plan, ctx)
        reference = f"result:{identifier}"
        evidence.append(reference)
        if result.disposition in {"budget_exhausted", "cancelled"}:
            failure = result.attempts[-1].evidence if result.attempts else {}
            raise BudgetExceeded(result.error or result.disposition,
                                 scope="cancelled" if result.disposition == "cancelled" else failure.get("budget_scope", "task"),
                                 budget_key=failure.get("budget_key"))
        if result.disposition == "framework_error":
            raise FrameworkFailure({"message": result.error, "result": reference})
        if result.status != "success" or not result.checks_passed or ctx.scenario.metric not in result.metrics:
            raise ProbeSelectionError("The parent ranking trial failed", evidence)
        measurements[identifier] = {"status": result.status, "reference": reference,
                                    "role": "parent", "metrics": result.metrics}
        super()._measure(request, scored, evidence, measurements)

    def __call__(self, request):
        selection = super().__call__(request)
        identifier = f"probe-{request.ctx.round_id}-parent"
        reference = self.services.store.get(f"probe_selection:{request.ctx.round_id}")["candidates"][identifier]
        return selection.model_copy(update={"probe_evidence": {**selection.probe_evidence, "parent_trial": reference}})


class RankingTrialAnalysis(EffectAnalysisMethod):
    def __call__(self, request):
        if request.plan.kind == "probe":
            return ResultAnalysis(summary="Measured full-catalog NDCG@10 on probe users.")
        return super().__call__(request)


class RankingTrialMemory:
    def __init__(self, services):
        self.store = services.store

    def __call__(self, request):
        result, ctx = request.evidence.result, request.ctx
        screening = self.store.get(f"probe_selection:{ctx.round_id}", {}).get("candidates", {})
        trials = []
        for experiment, measurement in screening.items():
            raw = self.store.get(f"execution_plan:{experiment}", {}).get("proposal", {})
            trials.append({"experiment": experiment, "component": raw.get("change_object"),
                           "hypothesis": raw.get("hypothesis"), "status": measurement["status"],
                           "probe_metrics": measurement.get("metrics", {})})
        facts = {"trials": trials, "formal_experiment": result.experiment_id,
                 "promoted": self.store.get("champion", {}).get("experiment_id") == result.experiment_id,
                 "parent_probe_diagnosis": diagnostics(ctx.champion),
                 "candidate_probe_diagnosis": diagnostics(result)}
        return DistilledExperience(memories=[MemoryDraft(fact=json.dumps(facts, ensure_ascii=False),
            interpretation="Probe rankings and the observed promotion decision.",
            recommendation="Use these trials to diversify future edits and avoid repeating weak recipes.",
            conditions=f"HSTU ranking protocol {ctx.scenario.protocol_id}")])
