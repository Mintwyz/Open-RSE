from openrse.contracts import EvolutionUpdate, ExperimentResult, ResearchContext
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.evolution.steps import ApplyUpdateStep, DistillExperienceStep, SelectEvidenceStep
from openrse.methods import MethodRegistry, MethodServices
from openrse.workflow import write_json


class EvolutionModule:
    def __init__(self, services: MethodServices, registry: MethodRegistry):
        self.store = services.store
        self.select_evidence = SelectEvidenceStep(services, registry)
        self.distill_experience = DistillExperienceStep(services, registry)
        self.apply_update = ApplyUpdateStep(services, registry)

    def run(self, result: ExperimentResult, ctx: ResearchContext) -> EvolutionUpdate:
        evidence = self.select_evidence.run(EvidenceInput(ctx=ctx, result=result))
        experience = self.distill_experience.run(DistillInput(ctx=ctx, evidence=evidence))
        receipt = self.apply_update.run(UpdateInput(
            ctx=ctx, result=result, evidence=evidence, experience=experience,
        ))
        update = EvolutionUpdate(
            update_id=f"evolve-{result.experiment_id}",
            source_experiment=result.experiment_id,
            before_version=ctx.memory_version,
            after_version=receipt.after_version,
            memory_ids=receipt.memory_ids,
            updates=receipt.updates,
        )
        write_json(ctx.run_dir / "rounds" / ctx.round_id / "evolution.json", update)
        return update

