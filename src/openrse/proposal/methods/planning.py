"""Proposal planning method implementations."""
from __future__ import annotations
import hashlib
from openrse.contracts import ExperimentPlan, PlanDetails
from openrse.methods import MethodServices
from openrse.proposal.interfaces import PlanInput
from openrse.proposal.interfaces import complete, plan_response
from openrse.proposal.methods.common import ActionMethod, active_rule_content


class FeaturePlanBuilder(ActionMethod):

    def __call__(self, request: PlanInput) -> PlanDetails:
        return scoped_plan(self.services, request, "feature")


class ModelPlanBuilder(ActionMethod):

    def __call__(self, request: PlanInput) -> PlanDetails:
        return scoped_plan(self.services, request, "model")


def scoped_plan(services, request, domain, *, mechanism=None):
    return finish_plan(services, request, complete(services.reasoner, "build_plan", {
        "round_id":request.ctx.round_id, "planning_domain":domain,
        **({"frozen_mechanism": mechanism, "mechanism_instructions":
            "Implement the supplied program verbatim. Preserve the fixed training and evaluation controls. "
            "Describe the exact executable intent and mechanism checks using the permitted observation inputs. "
            "Leave execution overrides and changes empty."} if mechanism else {}),
        "goal": request.ctx.scenario.goal, "source_mode": request.ctx.scenario.source_mode,
        "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
        "proposal":request.proposal.model_dump(mode="json"),
        "constraints":request.scope.constraints, "knowledge":request.knowledge.model_dump(mode="json"),
        "execution_budget": execution_budget(request.ctx.scenario),
        **planning_execution_context(services, request),
        "observation_requirements": observation_requirements(services),
        "research_rules": active_rule_content(services, request.ctx),
        "planning_instructions": "Locate changes from the current source rather than preset task actions. "
            "State a falsifiable hypothesis, control, concrete implementation and executable observations. "
            "Observation expectations must describe the intended behavior before implementation, not merely check that files changed. "
            "Use the supplied execution limits; do not change the evaluator or protected data.",
        "checks_required": {
            "feature": "features derived from allowed training inputs; same transform and schema at inference; "
                       "evidence the feature reaches the model",
            "recrsi_mechanism": "the promised runtime effect on each selected axis against a matched reference",
        }.get(domain, "tensor dimensions, actual forward/gradient participation, checkpoint round trip")},
        requested_plan(services, request), PlanDetails))


def requested_plan(services, request):
    from functools import partial
    from openrse.execution.interfaces import observation_capabilities
    from openrse.evolution.policy import active_rules, matches
    rule_observations = {"rule-" + hashlib.sha256(rule["id"].encode("utf-8")).hexdigest()[:16]: rule["check"]
        for rule in active_rules(services, request.ctx)
        if rule["kind"] == "require_check" and matches(rule, request.proposal)}
    capabilities = getattr(services.adapter, "execution_capabilities", None)
    validate_parameters = getattr(services.adapter, "validate_execution_parameters", None)
    resolver = getattr(services.adapter, "resolve_execution_spec", None)
    from openrse.runtime.research_context import experiment_context
    controls = experiment_context(services, request.ctx, request.kind)["effective_execution"]
    frozen = None
    if (request.selection and request.selection.probe_experiment_id
            and services.config.probe_selection == "implementation"):
        raw = services.store.get("execution_plan:" + request.selection.probe_experiment_id)
        if raw is None:
            raise ValueError("Selected implementation lacks its frozen probe plan")
        probe = ExperimentPlan.model_validate(raw)
        if probe.proposal != request.proposal or probe.kind != "probe":
            raise ValueError("Selected implementation belongs to a different proposal")
        frozen = probe.details.observations
    return plan_response(request, observation_requirements(services)["required_kinds"],
        parent_control_supported=getattr(services.adapter, "supports_parent_ranking_control", False),
        execution_capabilities=capabilities(request.ctx.scenario) if callable(capabilities) else None,
        observation_capabilities=observation_capabilities(services.adapter, request.ctx.scenario),
        required_rule_observations=rule_observations,
        parameter_validator=partial(validate_parameters, request.ctx.scenario) if callable(validate_parameters) else None,
        execution_controls=controls,
        execution_validator=partial(resolver, request.ctx.scenario, request.kind) if callable(resolver) else None,
        frozen_observations=frozen,
        fixed_source_execution=services.config.methods.build_plan == "mechanism_plan")


def planning_execution_context(services, request):
    """Expose the actual parameter injection contract and the measured selection to every planner."""
    from openrse.runtime.research_context import execution_evidence
    capabilities = getattr(services.adapter, "execution_capabilities", None)
    from openrse.runtime.research_context import experiment_context
    purpose = experiment_context(services, request.ctx, request.kind)
    return {"experiment_purpose": purpose, "execution_budget": purpose["effective_execution"],
        "method_requirements": planning_requirements(services.config.methods.build_plan),
        "execution_capabilities": capabilities(request.ctx.scenario) if callable(capabilities) else {},
        "research_execution": execution_evidence(services, request.ctx, None,
            selected_probe_id=request.selection.probe_experiment_id if request.selection else None),
        "selected_probe": request.selection.probe_evidence if request.selection else None,
        "selected_probe_plan": services.store.get("execution_plan:" + request.selection.probe_experiment_id)
            if request.selection and request.selection.probe_experiment_id else None,
        "probe_selection": services.config.probe_selection,
        "execution_instructions": "Research parameters are passed through execution.parameters using the supplied encoding. "
            "A valid parameter-only experiment does not require a source edit. Inspect the actual launcher and declared CLI. "
            "For a selected measured probe retain its research parameters and entrypoint; use the formal execution budget. "
            "In implementation selection reuse the measured source exactly. Omit observations to inherit the frozen probe observations; "
            "do not redesign or repair the selected algorithm in the formal plan. Record discovered algorithmic "
            "improvements for the next research round. Native training receipts already verify requested "
            "execution parameters and consumed budgets; avoid duplicating these with a synthetic training pipeline. "
            "Research observations record supported, refuted, checker-error or unavailable evidence, not mandatory score gains. "
            "Check phase consistency before freezing: a zero-initialized residual contributes zero before training; "
            "intent can check its wiring, shapes and learnability, while nonzero contribution or trained ablation "
            "belongs in mechanism after training. Do not require pre-training ablation to change a deliberately zero output. "
            "For warmup distinguish first-step lr, peak/base lr and terminal lr, stating the step indexing. "
            "Ensure the intended schedule satisfies each frozen value; do not repair a contradiction by reinterpreting "
            "first-step as peak after execution. These are planning requirements, not additional training runs. "
            "Fixing an initialization seed is reproducible; resetting the same random seed before each forward pass "
            "reproduces dropout masks. Assess stochastic participation using consecutive calls without resetting the seed."}


def execution_budget(scenario):
    execution = getattr(scenario, "execution", None)
    return execution.model_dump(mode="json") if execution is not None else {}


def observation_requirements(services):
    from openrse.execution.interfaces import observation_capabilities
    methods = services.config.methods
    required = []
    if methods.implement_and_check == "intent_verification":
        required.append("intent")
    if methods.run_training == "mechanism_verification":
        required.append("mechanism")
    return {"required_kinds": required,
        "capabilities": observation_capabilities(services.adapter, services.config.scenario),
        "binding_instructions": "Bind execution observations to a capability, its listed inputs and a comparison. "
            "Result Analyzer computes task-defined fixed segments after formal scoring. "
            "Keep segment questions and expected metric gains in the research hypothesis; do not add segment observations "
            "or diagnostic completeness requirements to execution checks. "
            "The capability fixes the executor and phase. Task preflight observations execute in the trusted evaluation job. "
            "Use invariance for behavior the parent already satisfies. For change, state parent_behavior and candidate_behavior "
            "from source evidence, and test a difference the actual parent fails. A baseline output invariant is not a new mechanism. "
            "Use measurement for post-evaluation metrics, with improvement recorded as a research outcome. "
            "Every quantity in question/criterion must be obtainable from declared inputs. "
            "Keep missing provenance counters out of required grouping criteria. "
            "Task preflight criteria must express exactly the advertised check and its structured control parameters.",
        "execution_phases": {
        "cpu_intent": {"when": "after implementation, before candidate training",
            "available": "candidate and parent source; synthetic CPU inputs; existing parent receipts and weights",
            "unavailable": "trained candidate checkpoint, candidate training measurements or formal scores"},
        "cpu_mechanism": {"when": "after candidate training, before formal evaluation",
            "available": "candidate and parent source, training receipts and checkpoints; synthetic CPU inputs",
            "unavailable": "candidate formal scores or formal labels"},
        "segments": {"when": "after formal evaluation",
            "available": "sanitized public metadata, aligned predictions and evaluator-computed group metrics",
            "unavailable": "formal labels in the task-defined grouping program",
            "execution_gate": False}},
        "cpu_observer_environment": {"device": "cpu", "task_data_environment": False,
            "instruction": "cpu_intent and cpu_mechanism have no GPU or OPENRSE_INPUT. Use small synthetic inputs or supplied artifacts; "
                "do not require the configured training data loader or launch training inside a check."},
        "instruction":
        "For each required kind, include an observation with a stable name, research question and falsifiable criterion. "
        "Describe observable behavior using candidate/parent roles and the supplied artifact maps; do not freeze "
        "temporary absolute paths or incidental source/function names into a new criterion. "
        "Freeze what is to be observed, not a guessed source function name. The executor will resolve code and run the check. "
        "Each criterion must be decidable using the inputs available at its execution phase. "
        "Algorithmic score improvement is a research hypothesis assessed after formal evaluation, not an intent/mechanism gate. "
        "A mechanism criterion must establish actual participation, not only a changed setting or file. "
        "Post-evaluation diagnosis reports available evidence and unresolved questions separately from execution validity."}


def finish_plan(services, request, details):
    from openrse.evolution.policy import plan_checks
    if (request.selection and request.selection.probe_experiment_id
            and services.config.probe_selection == "implementation"):
        raw = services.store.get("execution_plan:" + request.selection.probe_experiment_id)
        if raw is None:
            raise ValueError("Selected implementation lacks its frozen probe plan")
        probe = ExperimentPlan.model_validate(raw)
        if probe.proposal != request.proposal or probe.kind != "probe":
            raise ValueError("Selected implementation belongs to a different proposal")
        details = details.model_copy(update={
            "observations": probe.details.observations,
            "implementation_task": "Reuse the selected measured probe source unchanged. "
                                   "Run the formal training budget and fixed evaluation protocol.",
        })
    if request.ctx.scenario.source_mode == "source" and hasattr(details, "execution"):
        capabilities = getattr(services.adapter, "execution_capabilities", None)
        encoding = capabilities(request.ctx.scenario).get("parameters", {}).get("encoding", "scalar_cli") if callable(capabilities) else "scalar_cli"
        details = bind_selected_execution(request, details, parameter_encoding=encoding)
        from openrse.runtime.research_context import experiment_context
        defaults = {key: value for key, value in experiment_context(services, request.ctx, request.kind)["effective_execution"].items()
                    if value is not None}
        supplied = details.execution.model_dump(exclude_unset=True, exclude_none=True)
        parameters = {**defaults.get("parameters", {}), **supplied.get("parameters", {})}
        merged = {**defaults, **supplied, "parameters": parameters}
        for field in ("max_optimizer_steps", "max_epochs", "training_user_limit", "max_evaluation_users", "timeout_seconds"):
            maximum = defaults.get(field)
            if maximum is not None and merged.get(field, maximum) > maximum:
                raise ValueError(f"Plan {field} exceeds the declared task execution budget")
        for field in ("training_user_limit", "initialization"):
            if field in defaults and merged.get(field) != defaults[field]:
                raise ValueError(f"Plan {field} differs from the fixed task execution control")
        details = details.model_copy(update={"execution": type(details.execution).model_validate(merged)})
        validate_parameters = getattr(services.adapter, "validate_execution_parameters", None)
        if callable(validate_parameters):
            validate_parameters(request.ctx.scenario, details.execution.parameters, entrypoint=details.execution.entrypoint)
        kinds = {observation.kind for observation in details.observations if observation.required}
        missing = set(observation_requirements(services)["required_kinds"]) - kinds
        if missing:
            raise ValueError("Source plan lacks required frozen observations: " + ", ".join(sorted(missing)))
    return plan_checks(services, request, details)


def bind_selected_execution(request, details, *, parameter_encoding="scalar_cli"):
    """Keep the selected intervention while allowing the formal task's independent budget."""
    selected = request.selection.probe_evidence if request.selection else {}
    if not selected:
        return details
    if selected.get("proposal_id") != request.proposal.proposal_id:
        raise ValueError("Selected probe evidence refers to a different proposal")
    chosen = selected["execution"]
    parameters = chosen.get("parameters", {})
    supplied = details.execution.parameters
    from openrse.proposal.interfaces import equivalent_parameters
    if supplied and not equivalent_parameters(supplied, parameters, encoding=parameter_encoding):
        raise ValueError("Formal plan changed the selected probe research parameters")
    if details.execution.entrypoint is not None and details.execution.entrypoint != chosen.get("entrypoint"):
        raise ValueError("Formal plan changed the selected probe entrypoint")
    update = {"parameters": parameters, "entrypoint": chosen.get("entrypoint")}
    if request.ctx.scenario.execution.initialization is None:
        update["initialization"] = chosen.get("initialization")
    return details.model_copy(update={"execution": details.execution.model_copy(update=update)})


class TrainingPlanBuilder:
    """Plan training objectives, sampling and parameters with executable observations."""

    def __init__(self, services: MethodServices):
        self.services = services
        self.reasoner = services.reasoner

    def __call__(self, request: PlanInput) -> PlanDetails:
        return finish_plan(self.services, request, complete(self.reasoner, "build_plan", {
            "round_id": request.ctx.round_id, "proposal": request.proposal.model_dump(mode="json"),
            "goal": request.ctx.scenario.goal,
            "source_mode": request.ctx.scenario.source_mode,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "constraints": request.scope.constraints,
            "knowledge": request.knowledge.model_dump(mode="json"),
            "execution_budget": execution_budget(request.ctx.scenario),
            **planning_execution_context(self.services, request),
            "observation_requirements": observation_requirements(self.services),
            "research_rules": active_rule_content(self.services, request.ctx),
            "planning_domain": "training",
            "planning_instructions": (
                "Plan training/configuration changes for the selected proposal, including optimization settings "
                "and independently executable observations of the effective training settings. "
                "Freeze expected behavior before implementation. Preserve task constraints, execution budget and fixed evaluation protocol. "
                + ("State how to train and check the selected hypothesis. Let the implementation agent locate "
                   "the source changes needed for that hypothesis." if request.ctx.scenario.source_mode == "source"
                   else "Do not introduce feature-pipeline or model-architecture changes.")
            ),
        }, requested_plan(self.services, request), PlanDetails))


class DecodingPlanBuilder:
    """Plan fixed-checkpoint decoding changes using source and measured evidence."""
    def __init__(self, services):
        self.services = services
        self.reasoner = services.reasoner
        self.adapter = services.adapter

    def __call__(self, request: PlanInput) -> PlanDetails:
        control_supported = getattr(self.adapter, "supports_parent_ranking_control", False)
        return finish_plan(self.services, request, complete(self.reasoner, "build_plan", {
            "round_id": request.ctx.round_id, "proposal": request.proposal.model_dump(mode="json"),
            "goal": request.ctx.scenario.goal,
            "previous_trial": request.ctx.previous_trial.model_dump(mode="json") if request.ctx.previous_trial else None,
            "constraints": request.scope.constraints, "knowledge": request.knowledge.model_dump(mode="json"),
            "planning_domain": "decoding",
            "execution_budget": execution_budget(request.ctx.scenario),
            **planning_execution_context(self.services, request),
            "observation_requirements": observation_requirements(self.services),
            "research_rules": active_rule_content(self.services, request.ctx),
            **({"task_protocol": self.adapter.agent_context(request.ctx.scenario)} if control_supported else {}),
            "planning_instructions": "Plan a concrete, bounded decoding change for the selected hypothesis. "
                "Use supplied source and diagnostics. Preserve weights, search width, evaluation and data as "
                "defined in the supplied task protocol. " + (
                    "Specify the expected observation and checks. If the plan requires tuning, use the task's "
                    "calibration entrypoint within its edit permissions. If the plan requires exact parent rankings "
                    "under neutral settings, supply parent_ranking_control with the parameters and user_count. "
                    "Leave it null for other checks." if control_supported else
                    "Specify affected function bodies, expected observation and checks; do not plan training changes."
                ),
        }, requested_plan(self.services, request), PlanDetails))


def planning_requirements(method):
    method = "training_plan" if method == "default" else method
    requirements = {
        "feature_plan": (
            "Change a feature construction, representation or transformation from allowed inputs. "
            "A pure scoring-head, layer-count or loss change with unchanged features is a model/training "
            "intervention, not evidence that the feature method was exercised.",
            {"feature_definition": {
                "inputs": "Allowed input data and availability at prediction time",
                "transform": "Concrete changed feature computation or representation",
                "model_input": "Where that feature enters the actual model",
                "inference_consistency": "How training and inference apply the same definition"}}),
        "model_plan": (
            "Change model structure or computation; explain dimensions, forward/gradient participation "
            "and checkpoint round trip.", {}),
        "mechanism_plan": (
            "Implement the selected RecRSI program on its frozen construction reference, using its allowed anchors "
            "and parameters. Observe the promised runtime effect under the fixed training and scoring protocol.", {}),
        "training_plan": (
            "Change optimization, loss, sampling or training controls; show actual runtime consumption "
            "under the supplied budget, not merely a configuration edit.", {}),
        "decoding_plan": (
            "Change decoding or ranking while preserving the fixed weights and evaluation protocol.", {}),
    }
    description, details = requirements.get(method, ("Follow the selected method's declared contract.", {}))
    return {"method": method, "required_behavior": description, "plan_changes_evidence": details,
            "instructions": "Generate candidates that exercise this method. Explain alignment in change_object "
                "and verification; compare alignment when selecting. Preserve the selected proposal when planning. "
                "Describe plan_changes_evidence inside changes where applicable; never invent a feature merely "
                "to relabel an incompatible proposal. Report unresolved alignment explicitly. Repository analysis "
                "checks this against source; metadata alone is not proof. A method mismatch is research feedback, "
                "not a new execution blocker or permission restriction."}
