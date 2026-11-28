"""TIGER fixed-checkpoint decoding verification profile."""

CASES = {
    "model_estimate": "verify_behaviors:update_then_consume[selection_statistics]",
    "open": "proposal_instances:scope_instances_preserve_constraints_and_constrained_requires_them",
    "task_diagnostics": "proposal_instances:knowledge_instances_are_independently_selectable_and_composition_is_explicit",
    "fixed_protocol": "execution_methods:same_round_probes_and_formal_are_isolated_and_analysis_reaches_implementer",
    "effect_analysis": "execution_instances:effect_and_hypothesis_are_independent_methods",
    "segment_diagnostics": "verify_behaviors:subgroup_evidence",
}
PROTOCOL_TESTS = (
    "tests/test_tiger.py::test_source_and_checkpoint_are_pinned",
    "tests/test_tiger.py::test_validation_data_is_pinned",
    "tests/test_tiger.py::test_only_selected_function_bodies_can_change",
    "tests/test_tiger.py::test_fixed_protocol_rejects_boolean_scores_and_modified_predictions",
    "tests/test_tiger.py::test_manifest_rejects_different_training_protocol",
    "tests/test_tiger.py::test_decoding_planner_receives_actual_source_evidence",
)
