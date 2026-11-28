import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
from pydantic import BaseModel

from openrse.contracts import AppConfig, AgentTaskResult, ScenarioSpec
from openrse.runtime.environment import IsolatedEnvironment
from openrse.runtime.harnesses import MiniReasoner, EvidenceReasoner, HarnessRegistry, capability
from openrse.runtime.workspace import source_digest


class Answer(BaseModel):
    value: int


def case(tmp_path, executor="local", kind="analysis"):
    parent, candidate = tmp_path / "parent/workspace", tmp_path / "trial/workspace"
    for source, text in ((parent, "parent"), (candidate, "candidate")):
        source.mkdir(parents=True)
        (source / "model.py").write_text(text)
        artifacts = source.parent / "artifacts"
        artifacts.mkdir()
        (artifacts / "training.json").write_text(json.dumps({"source": text, "steps": 2}))
        (artifacts / "checkpoint.pt").write_bytes((text + "-weights").encode())
        (artifacts / "truth.npz").write_bytes(b"formal targets")
    config = AppConfig(scenario=ScenarioSpec(repository=parent, source_mode="source", executor=executor))
    champion = SimpleNamespace(artifacts=SimpleNamespace(workspace=parent), metrics={"ndcg": 0.1})
    ctx = SimpleNamespace(scenario=config.scenario, champion=champion, run_dir=tmp_path / "run", round_id="001",
                          capabilities={}, memories=[], previous_trial=None)
    result = SimpleNamespace(artifacts=SimpleNamespace(workspace=candidate))
    options = {"analysis": {"artifacts": candidate.parent / "artifacts"},
               "implementation": {"workspace": candidate}, "result": {"result": result},
               "distillation": {"evidence": SimpleNamespace(result=result)}}
    request = SimpleNamespace(ctx=ctx, **options[kind])
    seen = []

    class Runner:
        def run(self, task):
            seen.append(task)
            return AgentTaskResult(task_id=task.task_id, status="success", summary="fixture", data={"result": {"value": 7}})

    services = SimpleNamespace(config=config, adapter=None, runner=Runner())
    return services, request, seen, parent, candidate


@pytest.mark.parametrize("kind", ["analysis", "implementation", "result", "distillation"])
def test_reasoning_uses_the_actual_candidate_and_preserves_parent_view(tmp_path, kind):
    services, request, seen, parent, candidate = case(tmp_path, kind=kind)
    result = MiniReasoner(services, request, "hypothesis_analysis").complete("analyze_result", {}, Answer)
    assert result.value == 7
    task = seen[0]
    packet = json.loads((task.workspace / "input.json").read_text())
    facts = packet["research_context"]
    assert (Path(facts["repository"]) / "model.py").read_text() == "candidate"
    assert (Path(facts["parent_repository"]) / "model.py").read_text() == "parent"
    assert facts["source_sha256"] == source_digest(candidate)
    assert facts["parent_source_sha256"] == source_digest(parent)
    copied = Path(facts["candidate_artifacts"]["directory"]) / "training.json"
    assert json.loads(copied.read_text())["source"] == "candidate"
    assert facts["candidate_artifacts"]["files"]["checkpoint.pt"] == str((candidate.parent / "artifacts/checkpoint.pt").resolve())
    assert not (copied.parent / "truth.npz").exists()
    assert not (copied.parent / "checkpoint.pt").exists()


def test_docker_evidence_paths_resolve_to_readonly_receipts_and_weight_mounts(tmp_path):
    services, request, seen, _, candidate = case(tmp_path, executor="docker")
    metadata = request.ctx.run_dir / "segments/public"
    metadata.mkdir(parents=True)
    (metadata / "metadata.json").write_text("{}")
    payload = {"input": {"candidate_source": str(candidate), "candidate_artifacts": str(candidate.parent / "artifacts"),
                         "public_metadata": str(metadata)}}
    MiniReasoner(services, request, "mechanism_verification").complete("check", payload, Answer)
    task = seen[0]
    packet = json.loads((task.workspace / "input.json").read_text())
    assert packet["input"]["candidate_source"] == "/workspace/source"
    assert packet["input"]["candidate_artifacts"] == "/evidence/candidate"
    assert packet["input"]["public_metadata"] == "/evidence/inputs/public_metadata"
    assert task.context["task_python"] == "python"
    mounts = task.context["_evidence_mounts"]
    assert mounts["/evidence/candidate/checkpoint.pt"] == str((candidate.parent / "artifacts/checkpoint.pt").resolve())
    assert Path(mounts["/evidence/candidate"], "training.json").is_file()
    assert not Path(mounts["/evidence/candidate"], "truth.npz").exists()
    inbox = task.output_dir
    inbox.mkdir()
    environment = IsolatedEnvironment(task.workspace, inbox, "reasoner", 30, time.monotonic() + 60,
                                      evidence_mounts=mounts)
    evidence = [m for m in environment.mounts if m.guest.startswith("/evidence/")]
    assert len(evidence) == len(mounts) and all(not m.writable for m in evidence)
    assert not any("truth.npz" in str(m.host) for m in evidence)


def test_reasoner_cannot_silently_fallback_to_parent_when_candidate_missing(tmp_path):
    services, request, seen, _, _ = case(tmp_path)
    request.artifacts = tmp_path / "missing/artifacts"
    with pytest.raises(ValueError, match="candidate source is missing"):
        MiniReasoner(services, request, "hypothesis_analysis").complete("analyze", {}, Answer)
    assert not seen


def test_local_reasoner_mutating_original_weights_is_rejected(tmp_path):
    services, request, _, _, candidate = case(tmp_path)

    def run(task):
        (candidate.parent / "artifacts/checkpoint.pt").write_bytes(b"changed")
        return AgentTaskResult(task_id=task.task_id, status="success", data={"result": {"value": 7}})

    services.runner.run = run
    with pytest.raises(ValueError, match="read-only evidence"):
        MiniReasoner(services, request, "mechanism_verification").complete("check", {}, Answer)


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_checker_file_maps_resolve_the_same_visible_weights_and_receipts(tmp_path, executor):
    from openrse.runtime.research_context import evidence_artifact_files
    services, request, seen, parent, candidate = case(tmp_path, executor=executor)
    packet = {}
    for label, source in (("candidate", candidate), ("parent", parent)):
        root = source.parent / "artifacts"
        packet[label + "_artifacts"] = str(root.resolve())
        packet[label + "_artifact_files"] = {name: str(path.resolve())
                                               for name, path in evidence_artifact_files(root).items()}
    MiniReasoner(services, request, "mechanism_verification").complete("check", {"input": packet}, Answer)
    task = seen[0]
    visible = json.loads((task.workspace / "input.json").read_text())["input"]
    for label in ("candidate", "parent"):
        files = visible[label + "_artifact_files"]
        assert set(files) == {"checkpoint.pt", "training.json"}
        if executor == "local":
            assert Path(files["checkpoint.pt"]).read_bytes() == (label + "-weights").encode()
            assert json.loads(Path(files["training.json"]).read_text())["source"] == label
            assert not (Path(visible[label + "_artifacts"]) / "checkpoint.pt").exists()
        else:
            mounts = task.context["_evidence_mounts"]
            assert files["checkpoint.pt"] == f"/evidence/{label}/checkpoint.pt"
            assert Path(mounts[files["checkpoint.pt"]]).read_bytes() == (label + "-weights").encode()
            assert files["training.json"] == f"/evidence/{label}/training.json"
            assert json.loads(Path(mounts[f"/evidence/{label}"], "training.json").read_text())["source"] == label


def test_training_default_declares_conditional_reasoning_harness():
    registry = HarnessRegistry()
    assert capability("run_training", "default") == "reason"
    assert registry.resolve("run_training", "default", {}) == "mini_swe"
    assert registry.resolve("run_training", "default", {"run_training.default": "direct_llm"}) == "direct_llm"


@pytest.mark.parametrize("guest", ["/workspace/secret", "/evidence/../secret", "/evidence//bad"])
def test_evidence_mounts_cannot_escape_their_readonly_namespace(tmp_path, guest):
    with pytest.raises(ValueError, match="read-only research evidence"):
        IsolatedEnvironment(tmp_path, tmp_path, "reasoner", 30, time.monotonic() + 60,
                            evidence_mounts={guest: str(tmp_path)})
