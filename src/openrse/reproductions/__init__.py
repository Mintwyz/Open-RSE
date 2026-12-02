"""Paper mechanisms implemented as opt-in OpenRSE method instances."""


def paper_execution_controls(config, kind):
    """Paper comparisons share resource controls, including an unlimited population."""
    if kind != "formal" or not (config.recharness or config.virtualmle):
        return None
    return {key: value for key, value in config.scenario.execution.model_dump().items()
            if key not in {"parameters", "entrypoint"}}


def validate_paper_execution(config, kind, execution):
    for key, expected in (paper_execution_controls(config, kind) or {}).items():
        value = getattr(execution, key)
        if value is not None and value != expected:
            raise ValueError(f"Paper comparison changed the shared {key} control")


def validate_selection(config):
    methods = config.methods
    if config.recharness:
        expected = {"generate_proposals": "recharness_routed", "select_proposal": "recharness_group",
                    "select_evidence": "recharness_group_feedback",
                    "apply_update": "recharness_feedback"}
        if any(getattr(methods, key) != value for key, value in expected.items()):
            raise ValueError("RecHarness requires routed generation, grouped selection and attributed feedback")
        if config.proposal_count < 2:
            raise ValueError("RecHarness requires at least two trials per group; singleton advantage is zero")
        if sum(not arm.jump for arm in config.recharness.arms) < config.proposal_count:
            raise ValueError("RecHarness needs enough distinct local arms for a normal trial group")
        if sum(arm.jump for arm in config.recharness.arms) > 1:
            raise ValueError("This serial RecHarness implementation supports one structural jump arm")
        if config.scenario.source_mode != "source":
            raise ValueError("RecHarness requires source-mode execution")
    if config.virtualmle:
        if methods.retrieve_knowledge != "virtualmle_memory" or methods.distill_experience != "virtualmle_reflection" or methods.apply_update != "virtualmle_memory":
            raise ValueError("VirtualMLE requires hierarchical retrieval, reflection and memory update")
    choices = methods.model_dump()
    for choice in choices.values():
        for name in choice if isinstance(choice, list) else [choice]:
            if name.startswith("recharness_") and not config.recharness:
                raise ValueError("RecHarness methods require recharness configuration")
            if name.startswith("virtualmle_") and not config.virtualmle:
                raise ValueError("VirtualMLE methods require virtualmle configuration")
    if config.recharness and config.virtualmle:
        raise ValueError("Use separate runs to compare the two paper mechanisms")


def register_methods(registry):
    from .recharness import RoutedGenerator, GroupSelector, BanditFeedback, GroupEvidence
    from .virtualmle import HierarchicalMemory, ReflectionDistiller, MemoryUpdater
    registry.register("generate_proposals", "recharness_routed", RoutedGenerator,
                      description="Thompson routing before arm-conditioned hypothesis generation.")
    registry.register("select_proposal", "recharness_group", GroupSelector,
                      description="Serial equal-budget formal trials from a shared parent; reuse the measured winner.")
    registry.register("apply_update", "recharness_feedback", BanditFeedback,
                      description="Idempotent Beta updates, experiment skill and provisional jump retuning.")
    registry.register("select_evidence", "recharness_group_feedback", GroupEvidence,
                      description="Outcome and process evidence for every trial in the shared-parent group.")
    registry.register("retrieve_knowledge", "virtualmle_memory", HierarchicalMemory,
                      description="Session trajectory plus condition-matched transferable cognition.")
    registry.register("distill_experience", "virtualmle_reflection", ReflectionDistiller,
                      description="Evidence-grounded trial reflection and end-of-session cognition summary.")
    registry.register("apply_update", "virtualmle_memory", MemoryUpdater,
                      description="Persist short memory and export versioned, transferable long memory.")
