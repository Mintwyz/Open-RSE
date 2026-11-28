"""Small, explicit context packets and source snapshots for delegated tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def source_snapshot(workspace: Path) -> dict[str, str]:
    """Hash source bytes, excluding version-control internals and Python caches."""
    excluded = {".git", "__pycache__", ".pytest_cache", ".venv"}
    return {
        str(path.relative_to(workspace)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(workspace.rglob("*"))
        if path.is_file() and not excluded.intersection(path.relative_to(workspace).parts)
    }


def context_packet(goal: str, context: dict[str, Any], output_path: Path, task_id: str,
                   workspace: Path | None = None, call_limit: int | None = None, isolated=False,
                   response_schema: dict[str, Any] | None = None) -> str:
    source_location = "/workspace" if isolated else workspace.resolve().as_posix() if workspace else ""
    submission = "/submission/result.json" if isolated else output_path.as_posix()
    directory = "/submission" if isolated else output_path.parent.as_posix()
    public_context = dict(context)
    typed = response_schema is not None
    if typed:
        # Show one complete schema, not a business schema beside a conflicting
        # generic handoff example which omits its required data.result wrapper.
        public_context.pop("schema", None)
        public_context.pop("required_feasibility_schema_in_data_result", None)
    packet = bounded_context(public_context, str(context.get("role", "")))
    context_json = json.dumps(packet, ensure_ascii=False, default=str, indent=2)
    shape = {"task_id": task_id, "summary": "...", "data": {"files": [], "artifacts": [], "references": []}}
    contract = ""
    if typed:
        shape["data"]["result"] = {}
        business = dict(response_schema)
        definitions = business.pop("$defs", {})
        schema = {"type": "object", "additionalProperties": False,
            "required": ["task_id", "summary", "data"], "properties": {
                "task_id": {"type": "string", "const": task_id}, "summary": {"type": "string"},
                "data": {"type": "object", "required": ["result"], "properties": {
                    **{key: {"type": "array", "items": {"type": "string"}}
                       for key in ("files", "artifacts", "references")}, "result": business}}}}
        if definitions:
            schema["$defs"] = definitions
        contract = "Complete submission JSON schema:\n" + json.dumps(schema, ensure_ascii=False, indent=2) + "\n"
    shape_json = json.dumps(shape, ensure_ascii=False)
    return (
        f"Task ID: {task_id}\nGoal: {goal}\n"
        "Use only the supplied task scope. Finish the delegated task and return to the caller. "
        "Do not launch other agents or start formal training or full validation. "
        "The caller runs formal evaluation after your handoff; use small bounded checks.\n"
        + (f"Provider call limit: {call_limit}. Finish promptly and leave calls for writing, submitting "
           "and correcting your result. The limit is not reset after rejection.\n" if call_limit is not None else "")
        + f"Context:\n{context_json}\n{contract}"
        f"Write your result as UTF-8 JSON to this absolute path: {submission}\n"
        f"Output directory: {directory}\n"
        + (f"Source workspace (initial working directory): {source_location}\n" if workspace else "")
        + "Submission contract version: 2. data.files paths are relative to the source workspace, "
        "even if you cd elsewhere. data.artifacts paths are relative to the output directory. "
        "Absolute paths are accepted only inside the corresponding root. "
        "Do not prefix workspace-relative files with project-root paths or runs/.../workspace/. "
        "Do not list harness/project files in files or artifacts. Use data.references for informational "
        "external/harness citations; these are not validated or counted as task artifacts.\n"
        + ("Each shell starts fresh in /workspace. Use /submission for persistent check artifacts and scratch "
           "work across calls. /tmp lasts a single command. Use relative paths for data.files and data.artifacts. "
           if isolated else "On native Windows with Git Bash, quote paths and use forward slashes (D:/...). ") +
        "Use the task interpreter supplied in context for checks.\n"
        + f'Required JSON shape: {shape_json}. '
        + ('Replace data.result with the complete business object matching properties.data.properties.result above; '
           'the empty object is only a placeholder. Do not flatten business fields into data or data.details. '
           if typed else 'Put any extra facts under data (for example data.details), never in top-level details. ')
        + 'Only task_id, summary and data are allowed at top level. Keep the result compact. '
        'Populate files with actual workspace-relative source files used or modified.\n'
        "All files/artifacts you cite must exist. Only report checks that were actually run. "
        "You can write result.json and submit in one Bash tool call. Chain the successful write to the submission command "
        "with &&. Diagnostic output from the write is allowed. Submission command:\n"
        "openrse_submit\n"
    )


def bounded_context(context, role, limit=32000):
    """Keep hard constraints intact; bound repeated evidence when the role packet grows."""
    if len(json.dumps(context,default=str,ensure_ascii=False)) <= limit:
        return context
    def shorten(value, key):
        if isinstance(value,dict):
            result = {k:shorten(v,k) for k,v in value.items()}
            for field in ("excerpt", "text"):
                if isinstance(value.get(field), str) and len(result[field]) < len(value[field]):
                    result["excerpt_truncated" if field == "excerpt" else "truncated"] = True
            return result
        if isinstance(value,list):
            selected=value[-6:] if key=="memories" else value[:8] if key in {"sources","diagnostics","feedback"} else value
            return [shorten(v,key) for v in selected]
        if isinstance(value,str) and key in {"excerpt","text","summary","interpretation","recommendation"}:
            return value[:1200 if role=="repo_analyzer" else 800]
        return value
    return shorten(context,"")
