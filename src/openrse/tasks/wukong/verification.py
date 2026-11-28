"""WuKong probe screening verification profile."""

CASES = {
    "explicit_search": "verify_behaviors:explicit_candidates",
    "probe_screening": "verify_behaviors:probe_selects_measured_candidate",
    "training_plan": "verify_behaviors:domain_plan[wukong-training_plan]",
    "selection_statistics": "verify_behaviors:update_then_consume[selection_statistics]",
}
PROTOCOL_TESTS = ("tests/test_autorse_protocols.py::test_public_protocol[wukong]",)
