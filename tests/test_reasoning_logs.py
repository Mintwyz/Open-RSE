"""Research log views use the supplied experiment and attempt, never repository search."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openrse.contracts import AgentTaskResult
from openrse.runtime.harnesses import MiniReasoner
from openrse.runtime.workspace import file_digest, source_digest
from test_reasoning_evidence import Answer, case


def command_log(source, stage, text):
    directory = source.parent / stage
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "command.log"
    path.write_text(text, encoding="utf-8")
    (directory / "receipt.json").write_text(json.dumps({
        "status": "success", "returncode": 0, "fingerprint": stage + "-fingerprint",
        "started_at": 1, "finished_at": 2, "owner_token": "must-not-copy",
        "argv": ["private-command"], "elapsed_seconds": 1}), encoding="utf-8")
    return path


def facts_of(task):
    return json.loads((task.workspace / "input.json").read_text(encoding="utf-8"))["research_context"]


def visible_log(task, label, stage):
    entry = facts_of(task)["command_logs"][label][stage]
    if task.isolated:
        for guest, host in sorted(task.context["_evidence_mounts"].items(), key=lambda pair: len(pair[0]), reverse=True):
            if entry["path"].startswith(guest + "/"):
                return Path(host) / entry["path"][len(guest) + 1:]
        raise AssertionError("Explicit command log path is not mounted")
    return Path(entry["path"])


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_candidate_and_parent_log_views_are_redacted_and_addressable(tmp_path, monkeypatch, executor):
    services, request, seen, parent, candidate = case(tmp_path, executor=executor)
    secret = "test-private-api-value"
    monkeypatch.setenv(services.config.model.api_key_env, secret)
    for label, source in (("parent", parent), ("candidate", candidate)):
        for stage in ("training", "validation"):
            command_log(source, stage, f"{label} {stage} measured output {secret}")
    original = candidate.parent / "training/command.log"
    MiniReasoner(services, request, "hypothesis_analysis").complete("analyze", {"training_log": str(original)}, Answer)
    task = seen[0]
    facts = facts_of(task)
    for label in ("candidate", "parent"):
        for stage in ("training", "validation"):
            entry = facts["command_logs"][label][stage]
            snapshot = visible_log(task, label, stage)
            assert entry["status"] == "available" and not entry["truncated"]
            assert f"{label} {stage} measured output" in snapshot.read_text()
            assert secret not in snapshot.read_text()
            assert entry["snapshot_sha256"] == file_digest(snapshot)
            assert entry["command_receipt"]["fingerprint"] == stage + "-fingerprint"
            assert "owner_token" not in entry["command_receipt"] and "argv" not in entry["command_receipt"]
    payload = json.loads((task.workspace / "input.json").read_text())
    assert payload["training_log"] == facts["command_logs"]["candidate"]["training"]["path"]
    assert secret in original.read_text()  # Original execution evidence is untouched.
    assert "do not search the project root" in task.goal


def test_long_log_keeps_bounded_head_tail_and_masks_secrets_cut_at_boundaries(tmp_path, monkeypatch):
    services, request, seen, _, candidate = case(tmp_path)
    secret = "sensitive-credential-at-boundary"
    monkeypatch.setenv(services.config.model.api_key_env, secret)
    raw = bytearray(b"X" * 400_000)
    for start in (32 * 1024 - 5, len(raw) - 96 * 1024 - 5):
        raw[start:start + len(secret)] = secret.encode()
    log = command_log(candidate, "training", "")
    log.write_bytes(raw)
    MiniReasoner(services, request, "task_diagnostics").complete("diagnose", {}, Answer)
    task = seen[0]
    entry = facts_of(task)["command_logs"]["candidate"]["training"]
    copied = visible_log(task, "candidate", "training").read_text()
    assert entry["truncated"] and entry["omitted_bytes"] == 400_000 - 128 * 1024
    assert len(copied.encode()) < 128 * 1024 + 128
    assert copied[:32 * 1024].endswith("*****")
    assert copied[-96 * 1024:].startswith("*" * (len(secret) - 5))
    assert secret not in copied and "credential-at-boundary" not in copied
    assert entry["source_ranges"] == [{"start": 0, "bytes": 32 * 1024},
                                     {"start": 400_000 - 96 * 1024, "bytes": 96 * 1024}]


def test_log_provenance_tracks_retry_and_parent_prior_run(tmp_path):
    services, request, seen, _, _ = case(tmp_path / "fixture")
    current, prior = tmp_path / "current", tmp_path / "current-prior"
    candidate = current / "rounds/002/attempts/2/workspace"
    parent = prior / "rounds/001/workspace"
    for run, source in ((current, candidate), (prior, parent)):
        source.mkdir(parents=True)
        (source / "model.py").write_text("pass")
        (run / "state.sqlite").touch()
    request.ctx.run_dir = current
    request.ctx.round_id = "002"
    request.artifacts = candidate.parent / "artifacts"  # Log visibility does not require artifact files.
    request.plan = SimpleNamespace(experiment_id="formal-002", round_id="002")
    request.ctx.champion.artifacts.workspace = parent
    request.ctx.champion.experiment_id = "prior-001"
    request.ctx.champion.round_id = "001"
    command_log(candidate, "training", "current attempt two")
    command_log(parent, "training", "parent prior experiment")
    first = current / "rounds/002/workspace"
    command_log(first, "training", "obsolete attempt one")
    MiniReasoner(services, request, "hypothesis_analysis").complete("analyze", {}, Answer)
    task = seen[0]
    candidate_origin, parent_origin = (facts_of(task)["evidence_sources"][k] for k in ("candidate", "parent"))
    assert candidate_origin == {"source_role": "candidate", "source_path": str(candidate.resolve()),
        "run_dir": str(current.resolve()), "run_ownership": "identified", "round_id": "002",
        "experiment_id": "formal-002", "attempt": 2, "attempt_directory": str(candidate.parent.resolve()),
        "source_sha256": source_digest(candidate)}
    assert parent_origin["run_dir"] == str(prior.resolve())
    assert parent_origin["round_id"] == "001" and parent_origin["experiment_id"] == "prior-001"
    assert parent_origin["attempt"] == 1
    assert visible_log(task, "candidate", "training").read_text() == "current attempt two"
    assert visible_log(task, "parent", "training").read_text() == "parent prior experiment"


def test_missing_logs_do_not_fallback_to_old_build_or_other_attempt(tmp_path):
    services, request, seen, _, _ = case(tmp_path)
    command_log(tmp_path / "build/obsolete/workspace", "training", "wrong experiment measurements")
    MiniReasoner(services, request, "hypothesis_analysis").complete("analyze", {}, Answer)
    task = seen[0]
    facts = facts_of(task)
    assert all(entry["status"] == "unavailable" for stages in facts["command_logs"].values() for entry in stages.values())
    assert "wrong experiment" not in (task.workspace / "input.json").read_text()
    assert not list((task.workspace / "evidence_artifacts").rglob("command.log"))


def test_proposal_fallback_is_champion_evidence_not_an_unexecuted_candidate(tmp_path):
    services, request, seen, parent, _ = case(tmp_path)
    request = SimpleNamespace(ctx=request.ctx, plan=SimpleNamespace(experiment_id="not-executed", round_id="002"))
    request.ctx.champion.experiment_id = "baseline"
    request.ctx.champion.round_id = "000"
    command_log(parent, "validation", "champion measurement")
    MiniReasoner(services, request, "task_diagnostics").complete("diagnose", {}, Answer)
    task = seen[0]
    facts = facts_of(task)
    assert facts["source_role"] == "champion"
    assert set(facts["command_logs"]) == {"champion"}
    assert "candidate_artifacts" not in facts
    assert facts["evidence_sources"]["champion"]["experiment_id"] == "baseline"
    assert facts["evidence_sources"]["champion"]["run_ownership"] == "unavailable"
    assert visible_log(task, "champion", "validation").read_text() == "champion measurement"


def test_local_log_snapshot_mutation_is_rejected_without_changing_original(tmp_path):
    services, request, _, _, candidate = case(tmp_path)
    original = command_log(candidate, "training", "measured original")

    def run(task):
        visible_log(task, "candidate", "training").write_text("invented measurement")
        return AgentTaskResult(task_id=task.task_id, status="success", data={"result": {"value": 7}})

    services.runner.run = run
    with pytest.raises(ValueError, match="changed read-only evidence"):
        MiniReasoner(services, request, "hypothesis_analysis").complete("analyze", {}, Answer)
    assert original.read_text() == "measured original"
