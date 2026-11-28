"""Candidate settings and workflow capabilities for IntSR on Amazon Kindle."""

TASK = "intsr"
DATASET = "Amazon"
METRIC = "macro_ndcg_at_10"
SETTINGS = {"normalize_precomputed_queries": (1, 0)}
PLAN_KEYS = {"feature": "normalize_precomputed_queries"}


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
