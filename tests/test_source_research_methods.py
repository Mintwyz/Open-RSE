"""Source methods use research evidence rather than task preset action tables."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from openrse.contracts import (AppConfig, ArtifactBundle, DistilledExperience, EvidenceBundle,
    ExecutionSpec, ExperimentResult, KnowledgeBundle, PlanDetails, ProposalBatch,
    ProposalSpec, ResearchContext, ScenarioSpec, ScopeSpec)
from openrse.evolution.interfaces import UpdateInput
from openrse.evolution.methods import ResearchModelUpdater, ResearchToolsUpdater, observation
from openrse.methods import MethodServices
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput, PlanInput, SelectInput
from openrse.proposal.methods import (ExplicitSearchGenerator, LearnedGenerationGenerator,
    EvidenceReasoningGenerator, ProbeScreeningSelector, TaskDiagnostics, TrainingPlanBuilder)
from openrse.evolution.policy import read_checkpoint
from openrse.evolution.policy import descriptor, fit, load_model, predict
from openrse.evolution.policy import active_rules, plan_checks, prioritize
from openrse.store import RunStore
from openrse.workflow import write_json


def candidate(name):
    return ProposalSpec(proposal_id=name, hypothesis=f"Use {name} in the sequence representation",
        change_object=name, verification=f"Observe {name} on the actual forward path", expected_impact="Unmeasured")


class SourceReasoner:
    def __init__(self):
        self.calls = []

    def complete(self, task, payload, response_type):
        self.calls.append((task, payload))
        if task == "task_diagnostics":
            return response_type(interpretation="The current score function applies a fixed scale; test its ranking sensitivity.",
                hypotheses=["A richer sequence representation may distinguish tied items."],
                missing_evidence=["No causal intervention has been measured."],
                evidence=[payload["observed"]["sources"][-1]["source"]])
        if task == "build_plan":
            return PlanDetails(implementation_task="Apply the proposed source change", checks=["Compare fixed evaluation"],
                               execution=ExecutionSpec(parameters={"learning_rate": 0.003}))
        if payload.get("search_method") == "learned_mutation":
            parent = payload["learned_parents"][0]["proposal"]["change_object"]
            return ProposalBatch(proposals=[candidate(parent + "-refined")])
        return ProposalBatch(proposals=[candidate("attention"), candidate("regularization")])


@pytest.fixture
def source_case(tmp_path):
    repository = tmp_path / "source"
    repository.mkdir()
    (repository / "model.py").write_text("def score(x):\n    return x * 2\n", encoding="utf-8")
    scenario = ScenarioSpec(repository=repository, source_mode="source", adapter="hstu",
                            protocol_id="source-test", goal="Improve sequence ranking", metric="mse",
                            constraints=["Keep validation fixed"], probe_execution=ExecutionSpec(max_optimizer_steps=7))
    config = AppConfig(scenario=scenario, proposal_count=1,
                       harnesses={"build_plan.training_plan": "direct_llm"})
    champion = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline", status="success",
        protocol_id=scenario.protocol_id, metrics={"mse": 1.0}, checks_passed=True, code_version="parent-v1",
        artifacts=ArtifactBundle(workspace=repository))
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=scenario, champion=champion)
    reasoner = SourceReasoner()

    def forbidden(*args):
        raise AssertionError("Source methods must not consult the adapter preset action space")

    with RunStore(ctx.run_dir) as store:
        services = MethodServices(config=config, store=store, reasoner=reasoner,
                                  adapter=SimpleNamespace(actions=forbidden, normalize_action=forbidden))
        yield services, ctx, reasoner


def generate_request(ctx):
    return GenerateInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id, constraints=ctx.scenario.constraints),
                         KnowledgeBundle(), 1)


def test_source_explicit_search_discovers_and_freezes_candidates(source_case):
    services, ctx, reasoner = source_case
    method = ExplicitSearchGenerator(services)
    first = method(generate_request(ctx))
    assert first == method(generate_request(ctx))
    assert len(reasoner.calls) == 1 and not first.proposals[0].action
    assert services.store.get("search_space:001:explicit_search")["proposals"]
    assert "current" not in first.proposals[0].hypothesis


def test_diagnostics_contains_hashed_actual_parent_source(source_case):
    services, ctx, reasoner = source_case
    bundle = TaskDiagnostics(services)(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))
    source = next(entry for entry in bundle.sources if entry.source.startswith("source:"))
    assert "return x * 2" in source.excerpt and len(source.sha256) == 64
    assert ctx.champion.code_version in source.source
    assert reasoner.calls[0][0] == "task_diagnostics"
    assert reasoner.calls[0][1]["goal"] == ctx.scenario.goal
    assert reasoner.calls[0][1]["protocol"] == ctx.scenario.protocol_id
    assert bundle.diagnostics[0].values["metrics"] == ctx.champion.metrics
    assert bundle.diagnostics[1].kind == "agent_task_diagnosis"
    assert bundle.diagnostics[1].values["evidence_level"] == "agent_interpretation"
    assert bundle.diagnostics[1].values["missing_evidence"]


def test_diagnosis_receives_measured_parent_settings_not_only_configuration(source_case):
    from openrse.runtime.workspace import file_digest

    services, ctx, reasoner = source_case
    receipt = ctx.run_dir / "training.json"
    write_json(receipt, {"settings": {"num_blocks": 4}, "observed": {"num_blocks": 3},
                        "optimizer_steps": 20, "candidate_argv": ["python", "train.py", "--num-blocks", "3"]})
    ctx.champion.artifacts.files["training"] = receipt
    ctx.champion.artifacts.hashes["training"] = file_digest(receipt)
    bundle = TaskDiagnostics(services)(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))
    packet = reasoner.calls[0][1]
    parent = packet["measured_parent"]
    assert parent["experiment_id"] == ctx.champion.experiment_id
    assert parent["protocol_id"] == ctx.champion.protocol_id
    assert parent["observed_model_settings"] == {"num_blocks": 3}
    assert parent["recorded_settings"] == {"num_blocks": 4}
    assert parent["cli_parameters"]["num-blocks"] == 3
    assert parent["provenance"]["training"]["sha256"] == file_digest(receipt)
    source = next(row for row in bundle.sources if row.source == "experiment:baseline:execution")
    assert json.loads(source.excerpt) == parent
    assert len(reasoner.calls) == 1
    # Corrupted measurement receipts cannot silently become new measured facts.
    write_json(receipt, {"observed": {"num_blocks": 2}})
    with pytest.raises(ValueError, match="changed after evaluation"):
        TaskDiagnostics(services)(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))


@pytest.mark.parametrize("generator", [EvidenceReasoningGenerator, ExplicitSearchGenerator, LearnedGenerationGenerator])
def test_feature_method_intent_reaches_generation_selection_and_planning(source_case, generator):
    from openrse.proposal.methods import FeaturePlanBuilder, ModelEstimateSelector
    from openrse.proposal.methods import planning_requirements

    services, ctx, reasoner = source_case
    services.config.methods.build_plan = "feature_plan"
    proposals = generator(services)(replace(generate_request(ctx), count=2))
    expected = planning_requirements("feature_plan")
    assert reasoner.calls[0][1]["method_requirements"] == expected
    selected = proposals.proposals[0]
    captured = []

    class SelectionAndPlan:
        def complete(self, task, payload, response_type):
            captured.append((task, payload))
            assert payload["method_requirements"] == expected
            if task == "select_proposal":
                return response_type(proposal_id=selected.proposal_id, rationale="Feature direction selected")
            return PlanDetails(implementation_task="Keep the selected intervention", changes={"feature_definition": {
                "inputs": "Allowed sequence", "transform": "Recency feature",
                "model_input": "Sequence embedding", "inference_consistency": "Shared transform"}})

    updated = replace(services, reasoner=SelectionAndPlan())
    selection = ModelEstimateSelector(updated)(SelectInput(ctx, proposals, KnowledgeBundle()))
    result = FeaturePlanBuilder(updated)(PlanInput(ctx, selected, ScopeSpec(task_id=ctx.scenario.task_id),
                                                  selection=selection))
    assert captured[-1][1]["proposal"] == selected.model_dump(mode="json")
    assert result.changes["feature_definition"]["transform"] == "Recency feature"
    assert [task for task, _ in captured] == ["select_proposal", "build_plan"]
    assert "zero-initial" in captured[-1][1]["execution_instructions"]


@pytest.mark.parametrize("alter_receipt", ["none", "membership", "source", "predictions_identity"])
def test_source_diagnosis_consumes_only_bound_segment_scores(source_case, alter_receipt):
    from openrse.contracts import ResearchFeedback, ResultAnalysis
    from openrse.runtime.workspace import file_digest, source_digest

    services, ctx, reasoner = source_case
    champion = ctx.champion
    champion.code_version = source_digest(champion.artifacts.workspace)
    champion.analysis_status = "complete"
    root = ctx.run_dir / "rounds" / "000"
    segments = root / "segments"
    receipt = segments / "receipt.json"
    champion.artifacts.files["validation"] = root / "artifacts" / "validation.npz"
    champion.artifacts.hashes = {"validation": "a" * 64, "truth": "b" * 64}
    feedback = ResearchFeedback(kind="segments", summary="Measured group score.", evidence=[str(receipt)],
        values={"status": "available", "membership_policy": "partition", "coverage": 4, "total_rows": 4,
                "artifacts": {"current": "a" * 64, "truth": "b" * 64},
                "groups": {"short_history": {"rows": 4, "current": {"status": "available", "metrics": {"mse": 1.0}}}}})
    champion.analysis = ResultAnalysis(summary="Measured", feedback=[feedback])
    files = {}
    for name in ("program.json", "group.py", "membership.json"):
        write_json(segments / name, {"fixture": name})
        files[name] = file_digest(segments / name)
    write_json(receipt, {"files": files, "feedback": feedback.model_dump(mode="json")})
    if alter_receipt == "membership":
        write_json(segments / "membership.json", {"changed": True})
    if alter_receipt == "source":
        (champion.artifacts.workspace / "model.py").write_text("print('changed')\n", encoding="utf-8")
    if alter_receipt == "predictions_identity":
        champion.artifacts.hashes["validation"] = "c" * 64

    bundle = TaskDiagnostics(services)(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))
    observed = reasoner.calls[0][1]["observed"]
    groups = [item for item in bundle.diagnostics if item.kind == "measured_parent_segments"]
    if alter_receipt == "none":
        assert groups[0].values["groups"] == {"short_history": {"rows": 4, "score": 1.0}}
        assert observed["diagnostics"][1] == groups[0].model_dump(mode="json")
        assert groups[0].evidence == ["experiment:baseline:segments"]
        assert str(champion.artifacts.files["validation"]) not in json.dumps(observed)
    else:
        assert not groups
        assert all(source["source"] != "experiment:baseline:segments" for source in observed["sources"])


@pytest.mark.parametrize("harness", ["direct_llm", "mini_swe"])
def test_source_diagnosis_uses_selected_harness_and_reaches_generation(source_case, harness):
    from openrse.methods import build_registry
    from openrse.contracts import AgentTaskResult
    from openrse.proposal.steps import RetrieveKnowledgeStep

    services, ctx, reasoner = source_case
    services.config.model.backend = "litellm"
    services.config.methods.retrieve_knowledge = "task_diagnostics"
    services.config.harnesses = {"retrieve_knowledge.task_diagnostics": harness}
    delegated = []

    class Runner:
        def run(self, task):
            assert harness == "mini_swe", "direct_llm must never switch to an agent runner"
            delegated.append(task)
            packet = json.loads((task.workspace / "input.json").read_text(encoding="utf-8"))
            assert packet["goal"] == ctx.scenario.goal
            result = task.response_type(interpretation="Inspect the fixed scaling before changing the sequence model.",
                hypotheses=["Scaling alone may preserve ranking"], missing_evidence=["No intervention measurement"],
                evidence=[packet["observed"]["sources"][-1]["source"]])
            return AgentTaskResult(task_id=task.task_id, status="success", data={"result": result.model_dump(mode="json")})

    services = replace(services, runner=Runner())
    output = RetrieveKnowledgeStep(services, build_registry()).run(KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id)))
    assert len(delegated) == (harness == "mini_swe")
    assert len(reasoner.calls) == (harness == "direct_llm")
    assert output.diagnostics[0].values["metrics"] == {"mse": 1.0}
    assert output.diagnostics[-1].kind == "agent_task_diagnosis"

    class Capture:
        def complete(self, task, payload, response_type):
            assert payload["knowledge"]["diagnostics"][-1] == output.diagnostics[-1].model_dump(mode="json")
            return response_type(proposals=[candidate("targeted-diagnostic-hypothesis")])

    EvidenceReasoningGenerator(replace(services, reasoner=Capture()))(
        GenerateInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id), output, 1))


def test_source_diagnosis_rejects_invented_sources_and_propagates_reasoner_failure(source_case):
    services, ctx, _ = source_case

    class Invalid:
        def complete(self, task, payload, response_type):
            return {"interpretation": "An unverified claim", "evidence": ["invented-measurement"]}

    request = KnowledgeInput(ctx, ScopeSpec(task_id=ctx.scenario.task_id))
    with pytest.raises(ValueError, match="evidence"):
        TaskDiagnostics(replace(services, reasoner=Invalid()))(request)

    class Failed:
        def complete(self, *args):
            raise RuntimeError("diagnosis provider unavailable")

    with pytest.raises(RuntimeError, match="diagnosis provider unavailable"):
        TaskDiagnostics(replace(services, reasoner=Failed()))(request)


def test_learned_model_changes_mutation_parent_not_just_output_order(source_case):
    services, ctx, reasoner = source_case
    outputs = []
    for preferred in ("attention", "regularization"):
        rows = [{"run": "prior", "protocol": ctx.scenario.protocol_id, "action": {"direction": name},
                 "proposal": descriptor(candidate(name)), "parent_score": 1.0,
                 "gain": 1.0 if name == preferred else -1.0} for name in ("attention", "regularization")]
        path = ctx.run_dir / f"{preferred}.json"
        write_json(path, fit(rows, ctx.scenario.protocol_id))
        services.config.research_checkpoint = path
        result = LearnedGenerationGenerator(services)(generate_request(ctx))
        outputs.append(result.proposals[0].change_object)
        mutation = reasoner.calls[-1][1]
        assert mutation["search_method"] == "learned_mutation"
        assert mutation["learned_parents"][0]["proposal"]["change_object"] == preferred
    assert outputs == ["attention-refined", "regularization-refined"]
    assert all(event["details"]["checkpoint_sha256"] for event in services.store.events()
               if event["kind"] == "policy_generation")


def test_learned_generation_rejects_reordering_seeds(source_case):
    services, ctx, _ = source_case
    path = ctx.run_dir / "policy.json"
    write_json(path, fit([{"run": "prior", "protocol": ctx.scenario.protocol_id,
        "action": {"x": 1}, "proposal": descriptor(candidate("attention")), "parent_score": 1.0, "gain": 0.2}],
        ctx.scenario.protocol_id))
    services.config.research_checkpoint = path

    class CopiesSeed(SourceReasoner):
        def complete(self, task, payload, response_type):
            if payload.get("search_method") == "learned_mutation":
                return ProposalBatch(proposals=[ProposalSpec.model_validate(payload["learned_parents"][0]["proposal"])])
            return super().complete(task, payload, response_type)

    with pytest.raises(ValueError, match="not reorder"):
        LearnedGenerationGenerator(replace(services, reasoner=CopiesSeed()))(generate_request(ctx))


def test_source_probe_uses_planner_and_declared_equal_budget(source_case):
    services, ctx, reasoner = source_case
    plans = []

    def run(plan, context):
        plans.append(plan)
        return ctx.champion.model_copy(update={"metrics": {"mse": float(len(plans))}})

    select = ProbeScreeningSelector(replace(services, run_experiment=run))
    result = select(SelectInput(ctx, ProposalBatch(proposals=[candidate("attention"), candidate("regularization")]),
                               KnowledgeBundle()))
    assert result.proposal_id == "attention"
    assert len([call for call in reasoner.calls if call[0] == "build_plan"]) == 2
    assert all(plan.details.execution.max_optimizer_steps == 7 for plan in plans)
    assert all(plan.details.execution.parameters["learning_rate"] == 0.003 for plan in plans)
    assert len({plan.experiment_id for plan in plans}) == 2


def test_probe_preserves_explicit_direct_planner_without_hidden_mini_fallback(source_case):
    from openrse.methods import build_registry
    from openrse.proposal.steps import SelectProposalStep

    services, ctx, reasoner = source_case
    services.config.model.backend = "litellm"
    services.config.methods.select_proposal = "probe_screening"

    def unexpected_agent(*args, **kwargs):
        raise AssertionError("Explicit direct_llm planner must not inherit a MiniReasoner from its selector")

    services = replace(services, runner=SimpleNamespace(run=unexpected_agent),
                       run_experiment=lambda plan, context: ctx.champion)
    output = SelectProposalStep(services, build_registry()).run(
        SelectInput(ctx, ProposalBatch(proposals=[candidate("attention")]), KnowledgeBundle()))
    assert output.proposal_id == "attention"
    assert reasoner.calls[-1][0] == "build_plan"


def test_unspecified_probe_budget_is_left_for_task_execution_protocol(source_case):
    services, ctx, _ = source_case
    ctx.scenario.probe_execution = ExecutionSpec()
    plans = []

    def run(plan, context):
        plans.append(plan)
        return ctx.champion

    ProbeScreeningSelector(replace(services, run_experiment=run))(
        SelectInput(ctx, ProposalBatch(proposals=[candidate("attention")]), KnowledgeBundle()))
    raw = plans[0].model_dump(mode="json")
    restored = type(plans[0]).model_validate(raw)
    assert restored.details.execution.max_optimizer_steps is None
    assert restored.details.execution.max_evaluation_users is None
    assert restored.details.execution.initialization is None
    assert restored.details.execution.parameters == {"learning_rate": 0.003}


def test_plan_requires_frozen_observations_for_selected_checks(source_case):
    services, ctx, _ = source_case
    services.config.methods.implement_and_check = "intent_verification"
    request = PlanInput(ctx, candidate("attention"), ScopeSpec(task_id=ctx.scenario.task_id))
    with pytest.raises(ValueError, match="observations"):
        TrainingPlanBuilder(services)(request)


def update_request(services, ctx, *, experiment="exp-001", score=0.8, status="success"):
    proposal = candidate("attention")
    result = ctx.champion.model_copy(update={"experiment_id": experiment, "round_id": ctx.round_id,
        "kind": "formal", "metrics": {"mse": score}, "status": status, "code_version": experiment,
        "artifacts": ArtifactBundle(workspace=ctx.run_dir / "experiments" / experiment / "workspace")})
    services.store.set(f"execution_plan:{experiment}", {"proposal": proposal.model_dump(mode="json"),
                                                       "details": {"changes": {}}})
    return UpdateInput(ctx, result, EvidenceBundle(result=result), DistilledExperience())


def test_bootstrap_is_frozen_and_not_reported_as_promoted(source_case):
    services, ctx, _ = source_case
    method = ResearchModelUpdater(services)
    first = method(update_request(services, ctx)).updates[0]
    bootstrap = first.artifacts["bootstrap_checkpoint"].read_bytes()
    report = json.loads(first.artifacts["report"].read_text())
    assert report["bootstrap_available"] and not report["promoted"] and report["bootstrap_activated"]
    assert "checkpoint" not in first.artifacts
    ctx.capabilities["research_model"] = first
    second = method(update_request(services, ctx, experiment="exp-002", score=0.1)).updates[0]
    assert first.artifacts["bootstrap_checkpoint"].read_bytes() == bootstrap
    assert second.artifacts["bootstrap_checkpoint"] != first.artifacts["bootstrap_checkpoint"]
    assert len(json.loads((ctx.run_dir / "policies/observations.json").read_text())) == 2
    assert len(json.loads(first.artifacts["observations"].read_text())) == 1
    assert load_model(ctx, services.config)["training_count"] == 1
    model = read_checkpoint(first.artifacts["bootstrap_checkpoint"], ctx.scenario.protocol_id)
    assert model["training_count"] == 1 and model["training_runs"] == [ctx.run_dir.name]


def test_source_cold_start_then_consumes_local_measured_policy(source_case):
    services, ctx, reasoner = source_case
    first = LearnedGenerationGenerator(services)(generate_request(ctx))
    assert first.proposals and reasoner.calls[-1][1]["search_method"] == "learned_cold_start"
    assert not any(e["kind"] == "policy_inference" for e in services.store.events())
    update = ResearchModelUpdater(services)(update_request(services, ctx)).updates[0]
    ctx.capabilities["research_model"] = update
    ctx.round_id = "002"
    second = LearnedGenerationGenerator(services)(generate_request(ctx))
    assert second.proposals[0].change_object.endswith("-refined")
    assert reasoner.calls[-1][1]["search_method"] == "learned_mutation"
    assert reasoner.calls[-1][1]["policy_evidence"]["training_count"] == 1
    assert reasoner.calls[-1][1]["policy_evidence"]["exploratory_bootstrap"]


def test_source_model_trains_on_independent_runs_and_rejects_contaminated_incumbent(source_case):
    services, ctx, _ = source_case
    prior = {"run": "independent", "experiment": "prior", "protocol": ctx.scenario.protocol_id,
             "action": {"change_object": "attention"}, "proposal": descriptor(candidate("attention")),
             "parent_score": 1.0, "gain": 0.2}
    services.config.policy_observations = ctx.run_dir / "prior.json"
    write_json(services.config.policy_observations, [prior])
    receipt = ResearchModelUpdater(services)(update_request(services, ctx, score=0.8)).updates[0]
    report = json.loads(receipt.artifacts["report"].read_text())
    assert report["train"] == report["held_out"] == 1 and report["promoted"]
    model = read_checkpoint(receipt.artifacts["checkpoint"], ctx.scenario.protocol_id)
    assert model["training_runs"] == ["independent"]
    model["training_runs"] = [ctx.run_dir.name]
    services.config.research_checkpoint = ctx.run_dir / "contaminated.json"
    write_json(services.config.research_checkpoint, model)
    with pytest.raises(ValueError, match="overlaps current held-out run"):
        ResearchModelUpdater(services)(update_request(services, ctx, experiment="exp-002", score=0.7))


def test_source_rules_are_consumed_and_invalid_rules_rejected(source_case):
    services, ctx, _ = source_case
    updater = ResearchToolsUpdater(services)
    receipt = updater(update_request(services, ctx, score=1.1)).updates[0]
    ctx.capabilities["research_tools"] = receipt
    assert prioritize(services, ctx, [candidate("attention"), candidate("regularization")], "test")[0].change_object == "regularization"
    failed = update_request(services, ctx, experiment="exp-002", status="failed")
    assert observation(services.store, failed)["gain"] is None
    ctx.capabilities["research_tools"] = updater(failed).updates[0]
    request = PlanInput(ctx, candidate("attention"), ScopeSpec(task_id=ctx.scenario.task_id))
    from openrse.contracts import ObservationSpec
    from openrse.execution.interfaces import InvalidObservationPlan
    from openrse.proposal.methods import requested_plan
    with pytest.raises(InvalidObservationPlan, match="Bind required research rule"):
        plan_checks(services, request, PlanDetails(implementation_task="Apply attention"))
    import hashlib
    rule = next(rule for rule in active_rules(services, ctx) if rule["kind"] == "require_check")
    name = "rule-" + hashlib.sha256(rule["id"].encode()).hexdigest()[:16]
    bound = PlanDetails(implementation_task="Apply attention", observations=[ObservationSpec(
        name=name, kind="intent", question=rule["check"], criterion="Synthetic forward preserves finite output",
        capability="cpu_intent", inputs=["candidate_source", "synthetic_inputs"], comparison="invariance")])
    requested_plan(services, request).model_validate(bound.model_dump())
    checked = plan_checks(services, request, bound)
    assert checked.checks and "exp-002" in checked.checks[0]
    assert checked.observations[0].kind == "intent" and checked.observations[0].required
    assert plan_checks(services, request, checked).observations == checked.observations
    path = ctx.capabilities["research_tools"].artifacts["report"]
    content = json.loads(path.read_text())
    content["rules"][0]["kind"] = "change_evaluator"
    write_json(path, content)
    with pytest.raises(ValueError, match="cannot be activated"):
        active_rules(services, ctx)


def test_feature_model_can_score_unseen_proposals_and_rejects_corrupt_weights(source_case):
    services, ctx, _ = source_case
    model = fit([{"run": "independent", "protocol": ctx.scenario.protocol_id,
        "action": {"x": 1}, "proposal": descriptor(candidate("attention")), "parent_score": 1.0, "gain": 0.2}],
        ctx.scenario.protocol_id)
    assert isinstance(predict(model, descriptor(candidate("new-attention")), 1.0), float)
    model["weights"] = [0.1]
    path = ctx.run_dir / "bad-policy.json"
    write_json(path, model)
    with pytest.raises(ValueError, match="weights"):
        read_checkpoint(path, ctx.scenario.protocol_id)
