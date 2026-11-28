"""IntSR constrained feature planning verification profile."""

CASES = {
    "constrained": "proposal_instances:scope_instances_preserve_constraints_and_constrained_requires_them",
    "paper_retrieval": "proposal_instances:knowledge_instances_are_independently_selectable_and_composition_is_explicit",
    "feature_plan": "verify_behaviors:domain_plan[intsr-feature_plan]",
    "result_feedback": "evolution_instances:result_and_process_feedback_are_independent_and_default_composes",
    "process_feedback": "evolution_instances:result_and_process_feedback_are_independent_and_default_composes",
}
PROTOCOL_TESTS = (
    "tests/test_autorse_protocols.py::test_public_protocol[intsr]",
    "tests/test_autorse_protocols.py::test_intsr_validation_arguments",
)


# The pinned upstream task description is the public local text for retrieval.
KNOWLEDGE_FILE = "vendor/AutoRSE/benchmark/tasks/intsr_task/environment/README.md"


def knowledge_file(config):
    """Resolve the pinned task document both before preparation and after relocation."""
    import json
    from pathlib import Path

    if config.prepare_root is not None:
        return config.prepare_root / KNOWLEDGE_FILE
    manifest = config.scenario.task_manifest
    if manifest is None:
        raise ValueError("Named IntSR retrieval requires a prepared task manifest or an explicit knowledge path")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data["task"] != "intsr" or not isinstance(data["baseline"], str):
            raise ValueError("Expected an IntSR baseline in the prepared task manifest")
        return Path(data["baseline"]).parent / Path(KNOWLEDGE_FILE).name
    except (KeyError, OSError, TypeError) as exc:
        raise ValueError(f"Cannot resolve IntSR literature from prepared task manifest: {manifest}") from exc
