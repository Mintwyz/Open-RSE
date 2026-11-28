"""HSTU architecture verification profile."""

CASES = {
    "evidence_reasoning": "proposal_instances:default_proposal_flow_uses_training_instance_and_preserves_effective_scope",
    "model_plan": "verify_behaviors:domain_plan[hstu-model_plan]",
    "intent_verification": "verify_behaviors:hstu_checks[intent_verification]",
    "mechanism_verification": "verify_behaviors:hstu_checks[mechanism_verification]",
    "hypothesis_analysis": "execution_instances:effect_and_hypothesis_are_independent_methods",
}
PROTOCOL_TESTS = ("tests/test_autorse_protocols.py::test_public_protocol[hstu]",)
