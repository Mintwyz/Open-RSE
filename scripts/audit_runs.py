"""Audit existing canonical task runs and their independent behavioral evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from openrse.methods import build_registry
from openrse.config import archived_config, load_config
from openrse.runtime.workspace import runtime_manifest
from openrse.store import RunStore
from openrse.tasks import BUILTIN_TEMPLATES
from openrse.tasks.acceptance import task_plan
from openrse.runtime.workspace import file_digest
from openrse.workflow import write_json

ROOT = Path(__file__).resolve().parents[1]
PROFILES = tuple(BUILTIN_TEMPLATES)


# Published workflow compatibility baseline (42 registered methods covering 13 steps).
EXPECTED_METHODS = {'resolve_scope': ['open', 'constrained', 'default'],
 'retrieve_knowledge': ['paper_retrieval', 'task_diagnostics', 'historical_experience', 'default'],
 'build_plan': ['decoding_plan', 'feature_plan', 'model_plan', 'training_plan', 'default'],
 'generate_proposals': ['evidence_reasoning', 'explicit_search', 'learned_generation', 'default'],
 'select_proposal': ['model_estimate', 'probe_screening', 'default'],
 'analyze_repository': ['default'],
 'implement_and_check': ['default', 'intent_verification'],
 'run_training': ['default', 'mechanism_verification'],
 'evaluate': ['fixed_protocol', 'default'],
 'analyze_result': ['effect_analysis', 'hypothesis_analysis', 'default', 'segment_diagnostics'],
 'select_evidence': ['result_feedback', 'process_feedback', 'default'],
 'distill_experience': ['facts_only', 'reflective_summary', 'reusable_methods', 'default'],
 'apply_update': ['context_memory',
                  'selection_statistics',
                  'research_tools',
                  'research_model',
                  'default']}


def registry_evidence(catalog):
    actual={step:sorted(item["method_id"] for item in catalog if item["step"]==step)
            for step in {item["step"] for item in catalog}}
    expected={step:sorted(names) for step,names in EXPECTED_METHODS.items()}
    return {"count":len(catalog),"steps":len(actual),"matches":actual==expected,
            "ids":actual,"catalog_sha256":digest(catalog)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def task_config_path(task):
    return ROOT / "configs/tasks" / BUILTIN_TEMPLATES[task]


def frozen_code():
    roots = ("src/openrse", "configs/tasks", "scripts", "docker")
    files = {
        p.relative_to(ROOT).as_posix(): file_digest(p)
        for name in roots
        for p in (ROOT / name).rglob("*")
        if p.is_file() and (p.suffix in {".py", ".md", ".yaml", ".html"} or p.name == "Dockerfile")
    }
    files["pyproject.toml"] = file_digest(ROOT / "pyproject.toml")
    return digest(files)


# Only typed handoffs to the real downstream method parameter count. Evidence
# carried as a quotation in diagnostics or retry context has a different meaning.
INPUT_EDGES = {
    "resolve_scope": {"retrieve_knowledge":"scope","generate_proposals":"scope","build_plan":"scope"},
    "retrieve_knowledge": {"generate_proposals":"knowledge","select_proposal":"knowledge","build_plan":"knowledge"},
    "generate_proposals": {"select_proposal":"proposals"},
    "implement_and_check":{"analyze_result":"evidence.implementation"},
    "run_training":{"analyze_result":"evidence.training"},
    "build_plan": {"analyze_repository":"plan.details","implement_and_check":"plan.details"},
    "analyze_repository": {"implement_and_check":"repository"},
    "evaluate": {"analyze_result":"metrics"},
    "analyze_result": {"select_evidence":"result.analysis"},
    "select_evidence": {"distill_experience":"evidence","apply_update":"evidence"},
    "distill_experience":{"apply_update":"experience"},
}


def leaf_input(state, receipt):
    sha=receipt.get("input_sha256","")
    packet=state.get("method_input:"+sha)
    if not isinstance(packet,dict) or digest(packet)!=sha:
        return None
    return packet


def field_value(packet,path):
    for field in path.split("."):
        if isinstance(packet,list) and field.isdecimal() and int(field)<len(packet):
            packet=packet[int(field)]
        elif isinstance(packet,dict) and field in packet:
            packet=packet[field]
        else:
            return None
    return packet


def external_attestation(review, code, subject, run_ids):
    """Accept explicit independent evidence, anchored to this release and the exact runs."""
    record = review.get(subject, {})
    if (
        record.get("code") != code
        or record.get("runs") != run_ids
        or not record.get("reviewer")
        or record.get("passed") is not True
        or not record.get("finding")
    ):
        return False
    evidence = record.get("evidence", [])
    return bool(
        evidence
        and all(
            Path(ref["path"]).is_absolute()
            and Path(ref["path"]).is_file()
            and file_digest(Path(ref["path"])) == ref["sha256"]
            for ref in evidence
        )
    )


def named_consumption(review, subject, assigned, phase_states):
    """Resolve independently cited fields into actual named producer and consumer packets."""
    link=review.get(subject,{}).get("handoff",{})
    producer=link.get("producer",{})
    consumer=link.get("consumer",{})
    if not any(r.get("phase")==producer.get("phase") and r.get("component")==producer.get("key")
               for r in assigned.get("step_receipts",[])):
        return False
    source=phase_states.get(producer.get("phase"),{}).get(producer.get("key"),{})
    target_state=phase_states.get(consumer.get("phase"),{})
    target=target_state.get(consumer.get("key"),{})
    if not consumer.get("key","").startswith("method:") or not target or not source:
        return False
    packet=leaf_input(target_state,target)
    if packet is None or (producer.get("phase")==consumer.get("phase") and producer.get("key")==consumer.get("key")):
        return False
    # Check an independently identified, nontrivial value at the destination. Scalars require
    # the reviewer's explicit version/hash reference to avoid matching unrelated common literals.
    output=source.get("output")
    if producer.get("field"):
        output=field_value(output,producer["field"])
    dest=consumer.get("field","")
    edge=INPUT_EDGES.get(source.get("step"),{}).get(target.get("step"))
    allowed=[edge] if edge else []
    if source.get("step")=="select_proposal" and target.get("step")=="build_plan":
        allowed=["proposal.proposal_id"]
    if source.get("step")=="apply_update":
        allowed=["ctx.capabilities","ctx.memories"]
        if producer.get("phase")==consumer.get("phase") and source.get("round","")>=target.get("round",""):
            return False
    if not any(dest==edge or dest.startswith(edge+".") for edge in allowed):
        return False
    value=field_value(packet,dest)
    return bool(output and value==output and (isinstance(output,(dict,list)) or
                (isinstance(output,str) and (len(output)>=16 or dest=="proposal.proposal_id"))))


def validate_canonical_request(directory, config, plan):
    request = load(directory / "acceptance.request.json")
    actual = archived_config(request["config"])
    # The CLI can bind a different available executor and task interpreter.
    expected = config.model_copy(deep=True)
    expected.scenario.executor = actual.scenario.executor
    expected.scenario.python = actual.scenario.python
    base_methods = config.methods.model_dump()

    def effective_schedule(schedule):
        # Saved Workbench requests explicitly serialize default methods that a
        # canonical YAML may omit.
        return schedule | {"phases": [phase | {"methods": base_methods | phase["methods"]}
                                     for phase in schedule["phases"]]}

    if actual != expected or effective_schedule(request["plan"]) != effective_schedule(plan):
        raise ValueError("Saved request differs from the canonical task configuration or phases")


def audit_named(task, config, directory, review, code, runtime, *, canonical=True):
    from openrse.tasks.acceptance import refresh_report

    plan = task_plan(task, config)
    evidence = {"run_dir": str(directory or ""), "phases": {}, "missing": []}
    actual = {}
    phase_states = {}
    if directory:
        try:
            record = refresh_report(directory, persist=False)
            if record["task"] != task or record["backend"] != "litellm":
                raise ValueError("Run does not match the named live task")
            if canonical:
                validate_canonical_request(directory, config, plan)
            evidence["phases"] = {phase["label"]: {key: phase[key] for key in (
                "status", "expected_rounds", "provider_attempts", "provider_responses") if key in phase}
                for phase in record["phases"]}
            if not record["ok"]:
                raise ValueError("Formal phase execution is incomplete")
            for phase in record["phases"]:
                with RunStore(Path(phase["run_dir"]), create=False) as journal:
                    if (journal.get("runtime_manifest") or {}).get("source_sha256") != runtime:
                        raise ValueError(f"Named phase {phase['label']} differs from audited runtime")
                    phase_states[phase["label"]] = journal.snapshot()["state"]
            actual = {row["method"]: row for row in record["instances"]}
        except (OSError, KeyError, ValueError, sqlite3.Error) as exc:
            evidence["missing"].append(str(exc))
    else:
        evidence["missing"].append("named run directory")

    rows = []
    run_ids = {"named": str(directory or "")}
    for method in plan["assigned_methods"]:
        row = {"task": task, "method": method, "missing": []}
        rows.append(row)
        assigned = actual.get(method, {})
        if not any(r.get("component") for r in assigned.get("step_receipts", [])):
            row["missing"].append("adopted formal atomic input/output receipt")
        if not named_consumption(review, f"{task}/{method}/downstream_consumption", assigned, phase_states):
            row["missing"].append("verified producer output field and actual consumer input field in named journals")
        for check in ("positive", "negative", "downstream_consumption"):
            if not external_attestation(review, code, f"{task}/{method}/{check}", run_ids):
                row["missing"].append(f"independent evidence: {check}")
    return rows, evidence


def audit(folder, reviews, named):
    review = load(reviews) if reviews else {}
    named_dirs = load(named) if named else {}
    code, runtime = frozen_code(), runtime_manifest()["source_sha256"]
    registry = registry_evidence(build_registry().catalog())
    report = {"code": code, "runtime": runtime, "registry": registry, "missing": [], "profiles": {}, "instances": []}
    if not registry["matches"]:
        report["missing"].append("42 original registry identifiers in 13 steps")
    for task in PROFILES:
        config = load_config(task_config_path(task))
        directory = Path(named_dirs.get(task, folder / task)).resolve()
        rows, evidence = audit_named(task, config, directory, review, code, runtime)
        report["profiles"][task] = evidence
        report["instances"].extend(rows)
    report["accepted"] = (
        not report["missing"]
        and len(report["instances"]) == 28
        and all(not p["missing"] for p in [*report["profiles"].values(), *report["instances"]])
    )
    write_json(folder / "release-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--named", type=Path)
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    result = audit(folder, args.reviews, args.named)
    print(json.dumps({"accepted": result["accepted"], "report": str(folder / "release-report.json")}))
    return int(not result["accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
