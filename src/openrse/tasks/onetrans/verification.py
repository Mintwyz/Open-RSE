"""OneTrans research policy verification profile."""

CASES = {
    "learned_generation": "verify_behaviors:update_then_consume[learned_generation]",
    "research_tools": "verify_behaviors:update_then_consume[research_tools]",
    "research_model": "verify_behaviors:update_then_consume[research_model]",
}
PROTOCOL_TESTS = (
    "tests/test_autorse_protocols.py::test_public_protocol[onetrans]",
    "tests/test_verify_behaviors.py::test_verification_reuses_completed_run[onetrans]",
)


def prepare_loop(cfg, folder, prior_run):
    """Fit the research policy on independent observations before the two-round loop."""
    from openrse.evolution.policy import prepare_policy

    policy = folder / "policy"
    prepare_policy([prior_run], policy)
    cfg.research_checkpoint = policy / "checkpoint.json"
    cfg.policy_observations = policy / "observations.json"
