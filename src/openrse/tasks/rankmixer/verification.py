"""RankMixer cross-run memory verification profile."""

CASES = {
    "historical_experience": "verify_behaviors:independent_memory",
    "facts_only": "evolution_instances:facts_and_reflection_are_separate_distillers",
    "reflective_summary": "evolution_instances:facts_and_reflection_are_separate_distillers",
    "reusable_methods": "verify_behaviors:independent_memory",
    "context_memory": "evolution_methods:composite_memories_are_applied_once_with_stable_ids",
}
PROTOCOL_TESTS = (
    "tests/test_autorse_protocols.py::test_public_protocol[rankmixer]",
    "tests/test_verify_behaviors.py::test_verification_reuses_completed_run[rankmixer]",
)


def prepare_loop(cfg, folder, prior_run):
    """Retrieve measured experience from the independent run."""
    cfg.memory_source = prior_run
