"""Resolve method compatibility from the adapter and the selected execution protocol."""

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import entry_points

from openrse.tasks import AUTORSE_ADAPTERS, get_adapter


@dataclass(frozen=True)
class _Protocol:
    adapter: str
    source_mode: str
    training_mode: str
    interventions: bool


@lru_cache
def _adapter_for_capabilities(name):
    # Metadata only. Never inspect a workspace or share this instance with a run.
    return get_adapter(name)


def _protocol_supported(scenario, adapter):
    fixed_default = getattr(adapter, "default_training_mode", "retrain") == "fixed_checkpoint"
    if scenario.training_mode == "fixed_checkpoint" and not fixed_default:
        return False
    if scenario.training_mode == "retrain" and fixed_default and scenario.source_mode != "source":
        return False
    if scenario.interventions and scenario.source_mode != "source":
        return False
    return True


def method_support(scenario, step, method):
    """Check a registered atomic method, independently of external research inputs."""
    adapter = _adapter_for_capabilities(scenario.adapter)
    if not _protocol_supported(scenario, adapter):
        return False
    source = scenario.source_mode == "source" and getattr(adapter, "supports_source_research", False)
    fixed = (scenario.training_mode == "fixed_checkpoint" or
             scenario.training_mode == "task_default" and
             getattr(adapter, "default_training_mode", "retrain") == "fixed_checkpoint")
    if (step, method) in _RECRSI_METHODS:
        return source and not fixed and scenario.adapter == "hstu"
    if step == "build_plan":
        if method == "decoding_plan":
            return fixed
        if method in {"feature_plan", "model_plan"}:
            return not fixed and (source or method.removesuffix("_plan") in getattr(adapter, "plan_keys", {}))
        if method == "training_plan":
            return not fixed
    if step == "generate_proposals" and method in {"explicit_search", "learned_generation"}:
        return source or callable(getattr(adapter, "actions", None))
    if (step, method) == ("select_proposal", "probe_screening"):
        return source or getattr(adapter, "supports_short_probe", False)
    hook = {("implement_and_check", "intent_verification"): "verify_intent",
            ("run_training", "mechanism_verification"): "verify_mechanism",
            ("analyze_result", "segment_diagnostics"): "segments"}.get((step, method))
    return hook is None or source or callable(getattr(adapter, hook, None))


_RECRSI_METHODS = {
    ("retrieve_knowledge", "mech_space"),
    ("generate_proposals", "research_line"),
    ("select_proposal", "role_coverage"),
    ("build_plan", "mechanism_plan"),
}


def validate_task_selection(config, leaves):
    scenario = config.scenario
    adapter = _adapter_for_capabilities(scenario.adapter)
    if scenario.interventions and scenario.source_mode != "source":
        raise ValueError("Enumerable source interventions require source_mode=source")
    if not _protocol_supported(scenario, adapter):
        raise ValueError(f"{scenario.training_mode} is unsupported by adapter {scenario.adapter} in {scenario.source_mode} mode")
    for leaf in sorted(leaves):
        step, method = leaf.split(".", 1)
        if not method_support(scenario, step, method):
            raise ValueError(f"{method} is unsupported by adapter {scenario.adapter} under the selected protocol")
    if "generate_proposals.research_line" in leaves:
        if not {f"{step}.{name}" for step, name in _RECRSI_METHODS} <= leaves:
            raise ValueError("Research Line requires mech_space, role_coverage and mechanism_plan.")
        from openrse.proposal.methods.research_line import ROLE_INSTRUCTIONS

        if config.proposal_count != len(ROLE_INSTRUCTIONS):
            raise ValueError("Research Line requires one proposal slot for each of its four roles.")
    elif leaves.intersection({"select_proposal.role_coverage", "build_plan.mechanism_plan"}):
        raise ValueError("Role coverage and mechanism planning require Research Line hypotheses.")
    uses_dualevolve = "apply_update.dualevolve_orchestration" in leaves
    if uses_dualevolve != (config.dualevolve is not None):
        raise ValueError("DualEvolve lineage and its orchestration updater must be configured together.")
    if uses_dualevolve:
        if scenario.source_mode != "source" or not {"select_proposal.probe_screening", "apply_update.context_memory"} <= leaves:
            raise ValueError("DualEvolve requires source mode, probe screening and context memory.")
        if config.probe_selection != "implementation":
            raise ValueError("DualEvolve requires the low-budget winner's exact source for high-budget training.")
        if config.budget.max_rounds % len(config.dualevolve.beam_widths):
            raise ValueError("DualEvolve requires a complete beam schedule in each outer round.")
        controls = ("max_optimizer_steps", "max_epochs")
        if not any(getattr(scenario.execution, key) is not None and
                   getattr(scenario.probe_execution, key) is not None and
                   getattr(scenario.execution, key) > getattr(scenario.probe_execution, key) for key in controls):
            raise ValueError("DualEvolve needs a fixed probe budget below the formal training budget.")
    if not leaves.intersection({"generate_proposals.explicit_search", "generate_proposals.learned_generation"}):
        return
    if scenario.interventions:
        if config.proposal_count > len(scenario.interventions):
            raise ValueError("proposal_count exceeds the declared source interventions")
        return
    if scenario.source_mode == "source":
        return  # Source research derives its search space from the current goal and code.
    settings = getattr(adapter, "action_settings", None)
    if settings:
        plan_keys = getattr(adapter, "plan_keys", {})
        keys = {plan_keys.get(method.removeprefix("build_plan.").removesuffix("_plan"))
                for method in leaves if method.startswith("build_plan.")}
        key = next(iter(keys)) if len(keys) == 1 else None
        count = sum(len(values) - 1 for name, values in settings.items() if not key or name == key)
        if config.proposal_count > count:
            raise ValueError(f"Requested {config.proposal_count} proposals but the baseline action space permits at most {count}")


_ADAPTER_NAMES = sorted({*AUTORSE_ADAPTERS,
                         *(entry.name for entry in entry_points(group="openrse.task_adapters"))})
_CATALOG_PROTOCOLS = {
    f"{source}/{training}" + ("/interventions" if interventions else ""): [
        _Protocol(name, source, training, interventions) for name in _ADAPTER_NAMES
    ]
    for source in ("legacy", "source") for training in ("task_default", "fixed_checkpoint", "retrain")
    for interventions in ((False, True) if source == "source" else (False,))
}


def catalog_support(leaves):
    """Task support for atomic methods, aliases and the intersection of composite leaves."""
    return {key: [p.adapter for p in protocols if all(method_support(p, *leaf) for leaf in leaves)]
            for key, protocols in _CATALOG_PROTOCOLS.items()}
