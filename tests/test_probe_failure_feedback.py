"""Failed screening is a research observation, not an invented formal experiment."""
from pathlib import Path

from openrse.config import load_config
from openrse.contracts import ExperimentPlan, ExperimentResult, PlanDetails, ProposalSpec
from openrse.orchestrator import ResearchOrchestrator
from openrse.proposal.flow import ProposalModule
from openrse.proposal.methods import ProbeSelectionError
from openrse.store import RunStore
from openrse.workflow import write_json


ROOT = Path(__file__).resolve().parents[1]


def test_failed_screening_evolves_all_actual_probes_and_next_round_continues(tmp_path, monkeypatch):
    original_run = ProposalModule.run
    captured = []

    def fail_first(self, ctx):
        if ctx.round_id != "001":
            captured.append(ctx)
            return original_run(self, ctx)
        refs = []
        for index in range(2):
            experiment = f"probe-001-{index}"
            plan = ExperimentPlan(experiment_id=experiment, round_id=ctx.round_id,
                kind="probe", protocol_id=ctx.scenario.protocol_id, parent_id=ctx.champion.experiment_id,
                proposal=ProposalSpec(proposal_id=f"candidate-{index}", hypothesis=f"Failed candidate {index}",
                    change_object="learning rate", expected_impact="unmeasured", verification="train",
                    action={"learning_rate": 0.1 + index}),
                details=PlanDetails(implementation_task="Try candidate"))
            result = ExperimentResult(experiment_id=experiment, round_id=ctx.round_id, kind="probe",
                protocol_id=ctx.scenario.protocol_id, status="failed", disposition="failed", stage="build_plan",
                artifacts=ctx.champion.artifacts, code_version=ctx.champion.code_version,
                error=f"Candidate {index} planning failed")
            self.services.store.set(f"execution_plan:{experiment}", plan.model_dump(mode="json"))
            self.services.store.set(f"result:{experiment}", result.model_dump(mode="json"))
            write_json(ctx.run_dir / "rounds" / ctx.round_id / "experiments" / experiment / "result.json", result)
            refs.append(f"result:{experiment}")
        raise ProbeSelectionError("All measured probes failed", refs)

    monkeypatch.setattr(ProposalModule, "run", fail_first)
    config = load_config(ROOT / "configs/demo.yaml")
    config.methods.apply_update = ["context_memory", "selection_statistics"]
    directory = tmp_path / "run"
    summary = ResearchOrchestrator(config, directory).run()
    assert summary["stop_reason"] == "max_rounds"
    assert summary["formal_plans_started"] == 1
    assert summary["candidate_experiments"]["evaluated"] == 1
    assert len(captured) == 1
    assert captured[0].previous_trial.experiment_id == "probe-001-1"
    assert captured[0].previous_trial.diagnostic["screening"]["state"] == "no_viable_proposal"
    assert captured[0].memory_version == 1
    with RunStore(directory, create=False) as store:
        assert store.get("execution_plan:exp-001") is None
        assert store.get("round:001:active_plan") is None
        assert store.get("round:001:complete") is True
        assert store.get("round:002:complete") is True
        assert set(store.get("selection_statistics")) == {"probe-001-0", "probe-001-1", "exp-002"}
        assert store.get("champion")["kind"] == "formal"
        evidence = store.get("step:001:select_evidence")["output"]
        screening = next(p for p in evidence["process"] if "screening" in p["values"])
        assert len(screening["values"]["candidate_records"]) == 2
        assert all(row["result"]["status"] == "failed" for row in screening["values"]["candidate_records"])
