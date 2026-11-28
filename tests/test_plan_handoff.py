"""Recover a saved live planning draft without replaying completed provider calls."""

from dataclasses import replace

import pytest

from openrse.contracts import PlanDetails
from openrse.proposal.flow import ProposalModule
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, PlanInput, ScopeInput, SelectInput
from openrse.runtime.budget import call_context
from openrse.workflow import InterruptedStepError
from test_proposal_instances import RecordingReasoner, proposal, setup


class PlannerFixture(RecordingReasoner):
    action = {"target": "recommend", "caps": [1, 2]}

    def __init__(self, *, correction_matches):
        super().__init__()
        self.correction_matches = correction_matches

    def complete(self, task, payload, response_type):
        if task == "generate_proposals":
            self.calls.append((task, payload))
            candidates = [proposal(f"p{i}").model_copy(update={"action": self.action})
                          for i in range(payload["count"])]
            return response_type(proposals=candidates)
        if task != "build_plan":
            return super().complete(task, payload, response_type)
        self.calls.append((task, payload))
        repairing = "Correct the previous plan." in payload["constraints"][-1]
        if repairing:
            assert call_context.get()["harness"] == "test_planner"
            assert call_context.get()["instance"] == "decoding_plan"
            assert payload["proposal"]["action"] == self.action
            assert "unapproved_extra" in payload["constraints"][-1]
        changes = self.action if repairing and self.correction_matches else {"unapproved_extra": 99}
        return response_type(implementation_task="Implement selected caps", checks=["Validate top-10"], changes=changes)


def planning_case(setup, *, matches, live=True):
    services, registry, ctx, _ = setup
    services.config.model.backend = "litellm" if live else "scripted"
    services.config.methods.build_plan = "decoding_plan"
    services.config.harnesses = {"build_plan.decoding_plan": "test_planner",
                                "generate_proposals.evidence_reasoning": "direct_llm",
                                "select_proposal.model_estimate": "direct_llm"}
    reasoner = PlannerFixture(correction_matches=matches)
    registry.harnesses.register("test_planner", "1", "reason", lambda services, request, method: services)
    module = ProposalModule(replace(services, reasoner=reasoner), registry)
    scope = module.resolve_scope.run(ScopeInput(ctx))
    knowledge = module.retrieve_knowledge.run(KnowledgeInput(ctx, scope))
    proposals = module.generate_proposals.run(GenerateInput(ctx, scope, knowledge, services.config.proposal_count))
    selected = module.select_proposal.run(SelectInput(ctx, proposals, knowledge))
    chosen = next(p for p in proposals.proposals if p.proposal_id == selected.proposal_id)
    request = PlanInput(ctx, chosen, scope, knowledge)
    draft = module.build_plan.run(request)
    return module, request, draft, reasoner


def test_proposal_cannot_start_a_same_round_revision(setup):
    services, registry, ctx, _ = setup
    config_type = type(services.config)
    old_config = {**services.config.model_dump(mode="json"), "max_plan_revisions": 3}
    assert config_type.model_validate(old_config) == services.config
    assert "max_plan_revisions" not in config_type.model_json_schema()["properties"]
    module = ProposalModule(services, registry)
    revision = ctx.model_copy(update={"plan_revision": 1, "revision_of": "exp-001"})
    with pytest.raises(ValueError, match="new research round"):
        module.run(revision)
    assert not (ctx.run_dir / "rounds" / ctx.round_id / "plan.json").exists()


def test_live_resume_repairs_only_saved_draft_and_reuses_bound_receipt(setup):
    module, request, draft, reasoner = planning_case(setup, matches=True)
    store = module.services.store
    original = store.get("step:001:build_plan")
    paid = len(reasoner.calls)
    plan = module.run(request.ctx)
    assert len(reasoner.calls) == paid + 1
    assert plan.details.changes == request.proposal.action
    assert plan.constraints == request.scope.constraints
    assert store.get("step:001:build_plan") == original
    repair = store.get("step:001:plan_action_repair:build_plan")
    assert repair["status"] == "success" and repair["method"]["id"] == "decoding_plan"
    assert len(repair["method"]["inputs_sha256"]) == 64
    assert module.run(request.ctx) == plan and len(reasoner.calls) == paid + 1
    different_draft = PlanDetails(implementation_task="Changed outside the saved handoff", changes=draft.changes)
    with pytest.raises(InterruptedStepError, match="method changed"):
        module._repair_plan(request, different_draft)
    assert len(reasoner.calls) == paid + 1


@pytest.mark.parametrize("live", [False, True])
def test_conflicting_plan_stays_rejected_without_repeated_repairs(setup, live):
    module, request, _, reasoner = planning_case(setup, matches=False, live=live)
    paid = len(reasoner.calls)
    with pytest.raises(ValueError, match="differs from selected action"):
        module.run(request.ctx)
    assert len(reasoner.calls) == paid + int(live)
    assert not (request.ctx.run_dir / "rounds/001/plan.json").exists()
    repair = module.services.store.get("step:001:plan_action_repair:build_plan")
    if live:
        assert repair["status"] == "failed"
        with pytest.raises(InterruptedStepError, match="failed"):
            module.run(request.ctx)
        assert len(reasoner.calls) == paid + 1
    else:
        assert repair is None
