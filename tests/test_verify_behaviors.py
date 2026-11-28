"""Offline cases for actions, screening, provenance and measurement using tiny fixed inputs."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.methods import build_registry
from openrse.contracts import (
    EvidenceBundle,
    KnowledgeBundle,
    ProposalBatch,
    ScopeSpec,
)
from openrse.evolution.interfaces import UpdateInput
from openrse.proposal.interfaces import GenerateInput, PlanInput, SelectInput
from openrse.tasks import get_adapter
from openrse.tasks.tiger.protocol import file_hash
from openrse.tasks.tiger.adapter import TigerTaskAdapter
from openrse.workflow import write_json
from test_proposal_instances import setup, proposal
from test_evolution_instances import sample
from test_execution_instances import analysis_case


def method(services, step, name):
    return build_registry().resolve(step, name).factory(services)


def test_six_task_templates_use_the_verified_api():
    from pathlib import Path

    from openrse.config import load_config
    from openrse.tasks import AUTORSE_ADAPTERS

    templates = Path(__file__).resolve().parents[1] / "configs/tasks"
    configs = [load_config(path) for path in templates.glob("*.yaml")]
    assert sorted(cfg.scenario.adapter for cfg in configs) == sorted(AUTORSE_ADAPTERS)
    for cfg in configs:
        assert cfg.model.backend == "litellm"
        assert cfg.model.model_name == "openai/deepseek-v4.1-flash"
        assert cfg.model.temperature is None




def test_offline_verification_selects_only_requested_task(tmp_path):
    from pathlib import Path
    from runpy import run_path
    from xml.etree import ElementTree

    script = Path(__file__).resolve().parents[1] / "scripts/verify.py"
    assert run_path(str(script))["offline"](tmp_path, "intsr") == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["ok"] and all(check["passed"] for check in report["task_checks"])
    assert report["passed"] == report["total"] == 5
    assert {row["task"] for row in report["instances"]} == {"intsr"}
    protocols = [
        case.get("name")
        for case in ElementTree.parse(tmp_path / "pytest.xml").iter("testcase")
        if case.get("name", "").startswith("test_public_protocol[")
    ]
    assert protocols == ["test_public_protocol[intsr]"]


@pytest.mark.parametrize(
    "kind,problem,pytest_exit",
    [
        ("protocol", "skipped", 0),
        ("protocol", "failure", 1),
        ("preparation", "absent", 0),
        ("preparation", "error", 1),
    ],
)
def test_offline_requires_each_task_check(tmp_path, monkeypatch, kind, problem, pytest_exit):
    from pathlib import Path
    from runpy import run_path
    import subprocess
    from xml.etree import ElementTree as ET

    targets = {
        "protocol": "tests/test_autorse_protocols.py::test_public_protocol[hstu]",
        "preparation": "tests/test_autorse_preparation.py::test_prepare_and_reopen_task[hstu]",
    }
    target = targets[kind]

    def pytest_results(argv, cwd):
        suite = ET.Element("testsuite")
        assert target in argv
        for node in (arg for arg in argv if arg.startswith("tests/")):
            if node == target and problem == "absent":
                continue
            file, name = node.split("::")
            classname = ".".join(Path(file).with_suffix("").parts)
            case = ET.SubElement(suite, "testcase", classname=classname, name=name)
            if node == target:
                ET.SubElement(case, problem, message="fixture outcome")
        ET.ElementTree(suite).write(argv[argv.index("--junitxml") + 1])
        return subprocess.CompletedProcess(argv, pytest_exit)

    script = Path(__file__).resolve().parents[1] / "scripts/verify.py"
    monkeypatch.setattr(subprocess, "run", pytest_results)
    assert run_path(str(script))["offline"](tmp_path, "hstu") != 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] == report["total"] == 5
    assert not report["ok"] and report["pytest_exit"] == pytest_exit
    failures = [row for row in report["task_checks"] if not row["passed"]]
    assert [(row["check"], row["node"]) for row in failures] == [(kind, target)]
    assert failures[0]["problems"]


def test_independent_memory(sample, tmp_path):
    from openrse.orchestrator import ResearchOrchestrator
    from openrse.store import RunStore
    from openrse.proposal.interfaces import KnowledgeInput
    from openrse.evolution.interfaces import DistillInput

    services, ctx, result = sample
    evidence = EvidenceBundle(result=result)
    experience = method(services, "distill_experience", "reusable_methods")(
        DistillInput(ctx, evidence)
    )
    method(services, "apply_update", "context_memory")(
        UpdateInput(ctx, result, evidence, experience)
    )
    services.store.set("config", services.config.model_dump(mode="json"))
    services.store.set("status", "completed")
    controller = ResearchOrchestrator(services.config, tmp_path / "next")
    with RunStore(controller.run_dir) as fresh:
        controller.import_memory(fresh, ctx.run_dir)
        new = controller._context(fresh, "001")
        bundle = method(services, "retrieve_knowledge", "historical_experience")(
            KnowledgeInput(new, ScopeSpec(task_id=new.scenario.task_id))
        )
        assert len(bundle.memories) == 1 and "procedure" in bundle.memories[0].recommendation
        assert bundle.memories[0].memory_id.startswith(ctx.run_dir.name + ":")
        services.config.scenario.protocol_id = "other"
        with pytest.raises(ValueError, match="Incompatible"):
            controller.import_memory(fresh, ctx.run_dir)


@pytest.mark.parametrize(
    "task,name", [("intsr", "feature_plan"), ("hstu", "model_plan"), ("wukong", "training_plan")]
)
def test_domain_plan(setup, task, name):
    services, _, ctx, reasoner = setup
    build = method(services, "build_plan", name)
    scope = ScopeSpec(task_id=task, constraints=["Keep validation fixed"])
    plan = build(PlanInput(ctx, proposal(), scope))
    assert plan.changes and plan.checks
    assert reasoner.calls[-1][1]["planning_domain"] == name.removesuffix("_plan")
    assert reasoner.calls[-1][1]["constraints"] == scope.constraints


def test_explicit_candidates(setup):
    services, _, ctx, _ = setup
    services = replace(services, adapter=get_adapter("wukong"))
    (ctx.run_dir / "candidate").mkdir()
    ctx.champion.artifacts.workspace = ctx.run_dir / "candidate"
    write_json(ctx.champion.artifacts.workspace / "model.json", {"learning_rate": 0.001})
    request = GenerateInput(ctx, ScopeSpec(task_id="wukong"), KnowledgeBundle(), 2)
    generate = method(services, "generate_proposals", "explicit_search")
    batch = generate(request)
    assert {p.action["learning_rate"] for p in batch.proposals} == {0.0005, 0.002}
    assert generate(request) == batch
    with pytest.raises(ValueError, match="exhausted"):
        generate(replace(request, count=3))


def test_probe_selects_measured_candidate(setup):
    services, _, ctx, _ = setup
    called = []

    def experiment(plan, context):
        assert context == ctx and plan.kind == "probe"
        called.append(plan.experiment_id)
        return ctx.champion.model_copy(update={"metrics": {"mse": plan.proposal.action["lr"]}})

    services = replace(services, run_experiment=experiment)
    select = method(services, "select_proposal", "probe_screening")
    props = [proposal(str(i)).model_copy(update={"action": {"lr": i}}) for i in (3, 1)]
    request = SelectInput(ctx, ProposalBatch(proposals=props), KnowledgeBundle())
    assert select(request).proposal_id == "1" and len(set(called)) == 2
    props[0].action = {}
    with pytest.raises(ValueError, match="action"):
        select(request)


@pytest.mark.parametrize(
    "name", ["selection_statistics", "research_tools", "research_model", "learned_generation"]
)
def test_update_then_consume(sample, name):
    services, ctx, result = sample
    parent = result.model_copy(
        update={"metrics": {"mse": 1.0}, "experiment_id": "parent", "code_version": "v1"}
    )
    ctx.champion = parent
    action = {"learning_rate": 0.002}
    services.store.set(
        "execution_plan:exp-001", {"proposal": {"action": action}, "details": {"changes": action}}
    )
    services = replace(
        services, adapter=SimpleNamespace(actions=lambda _: [action, {"learning_rate": 0.0005}])
    )
    from openrse.contracts import DistilledExperience

    req = UpdateInput(ctx, result, EvidenceBundle(result=result), DistilledExperience())
    updater = method(
        services, "apply_update", "research_model" if name == "learned_generation" else name
    )
    if name in {"research_model", "learned_generation"}:
        rows = [
            dict(
                protocol=result.protocol_id,
                run="independent",
                action=action,
                parent_score=1.0,
                gain=0.6,
            )
        ]
        services.config.policy_observations = ctx.run_dir / "prior.json"
        write_json(services.config.policy_observations, rows)
    if name == "research_tools":
        result.metrics["mse"] = 1.0
    receipt = updater(req).updates[0]
    ctx.capabilities[receipt.target] = receipt
    report = json.loads(receipt.artifacts["report"].read_text())
    if name == "selection_statistics":
        updater(req)
        groups = services.store.get("action_statistics")
        assert list(groups.values()) == [{"measured": 1, "failed": 0, "total_gain": 0.6}]

        class Selector:
            def complete(self, task, payload, response):
                assert payload["statistics"] == groups
                return response(proposal_id="p", rationale="Used observed gain")

        select = method(replace(services, reasoner=Selector()), "select_proposal", "model_estimate")
        assert (
            select(
                SelectInput(ctx, ProposalBatch(proposals=[proposal("p")]), KnowledgeBundle())
            ).proposal_id
            == "p"
        )
        return
    request = GenerateInput(ctx, ScopeSpec(task_id="ranking"), KnowledgeBundle(), 2)
    if name == "research_tools":
        generate = method(services, "generate_proposals", "explicit_search")
        assert (
            report["deprioritize"] == [action] and generate(request).proposals[-1].action == action
        )
    else:
        assert report["promoted"] and report["train"] == report["held_out"] == 1
        generate = method(services, "generate_proposals", "learned_generation")
        assert generate(request).proposals[0].action == action
        ctx.scenario.protocol_id = "incompatible"
        with pytest.raises(ValueError, match="protocol"):
            generate(request)


def test_subgroup_evidence(analysis_case, tmp_path):
    services, request, _ = analysis_case
    adapter = TigerTaskAdapter()
    adapter.manifest = {"input": str(tmp_path)}
    users = np.array([3, 6])
    for sub, arrays in {
        "validation": {"user_ids": users, "target_items": [1, 1]},
        "train_sequences": {"user_ids": users, "offsets": [0, 1, 4]},
    }.items():
        folder = tmp_path / sub
        folder.mkdir()
        for key, value in arrays.items():
            np.save(folder / (key + ".npy"), value)
    out = tmp_path / "out"
    out.mkdir()
    top = np.tile(np.arange(1, 11), (2, 1))
    np.savez(out / "validation.npz", user_ids=users, top_items=top)
    parent = tmp_path / "parent.npz"
    np.savez(parent, user_ids=users, top_items=top[:, ::-1])
    request.ctx.champion.artifacts.files["validation"] = parent
    request.ctx.champion.artifacts.hashes["validation"] = file_hash(parent)
    analyze = method(replace(services, adapter=adapter), "analyze_result", "segment_diagnostics")
    req = replace(request, artifacts=out)
    feedback = analyze(req).feedback[0]
    assert all(r["users"] == 1 and r["delta"] > 0 for r in feedback.values.values())
    np.savez(out / "validation.npz", user_ids=users[::-1], top_items=top)
    with pytest.raises(ValueError, match="users"):
        analyze(req)


@pytest.mark.parametrize("task", ["rankmixer", "onetrans"])
def test_verification_reuses_completed_run(task, tmp_path):
    from importlib import import_module
    from pathlib import Path
    from openrse.config import load_config
    from openrse.store import RunStore

    config = load_config(next((Path(__file__).resolve().parents[1] / "configs/tasks").glob(f"{task}_*.yaml")))
    prior = tmp_path / "independent"
    observation = dict(action={"lr": 0.0005}, protocol="public-fixture", parent_score=0.5, gain=0.1)
    with RunStore(prior) as store:
        store.set("status", "completed")
        store.set("research_observations", {"exp-001": observation})
    profile = import_module(f"openrse.tasks.{task}.verification")
    profile.prepare_loop(config, tmp_path, prior)
    if task == "rankmixer":
        assert config.memory_source == prior
    else:
        assert config.methods.generate_proposals == "learned_generation"
        assert config.budget.max_rounds == 2
        assert json.loads(config.policy_observations.read_text()) == [
            {**observation, "run": prior.name, "experiment": "exp-001"}]
        assert (
            json.loads(config.research_checkpoint.read_text())["protocol"]
            == observation["protocol"]
        )


@pytest.mark.parametrize("name", ["intent_verification", "mechanism_verification"])
def test_hstu_checks(analysis_case, tmp_path, name):
    from openrse.contracts import AgentTaskResult
    from openrse.execution.interfaces import TrainingInput, ImplementationInput

    services, case, _ = analysis_case
    cfg = {"num_blocks": 4}
    workspace = tmp_path / "baseline"
    write_json(workspace / "model.json", cfg)
    out = tmp_path / "artifacts"
    write_json(out / "training.json", {"observed": cfg})
    case.plan.kind = "baseline"
    adapter = get_adapter("hstu")
    adapter.scenario = case.ctx.scenario
    log = tmp_path / "log"
    log.touch()
    services = replace(
        services,
        adapter=adapter,
        jobs=SimpleNamespace(
            run=lambda *a, **k: SimpleNamespace(returncode=0, timed_out=False, log_path=log)
        ),
    )
    if name == "intent_verification":
        run = method(services, "implement_and_check", name)
        req = ImplementationInput(
            case.ctx,
            case.plan,
            workspace,
            tmp_path,
            AgentTaskResult(task_id="b", status="success", summary="ok"),
        )
        assert run(req).intent_checks[0].values == cfg
        write_json(workspace / "model.json", {"num_blocks": 100})
        with pytest.raises(ValueError, match="Invalid"):
            run(req)
    else:
        case.ctx.scenario.task_manifest = tmp_path / "manifest"
        run = method(services, "run_training", name)
        req = TrainingInput(case.ctx, case.plan, workspace, out, tmp_path)
        assert run(req).mechanism_checks[0].values == cfg
        write_json(out / "training.json", {"observed": {"num_blocks": 3}})
        with pytest.raises(ValueError, match="mechanism"):
            run(req)


def test_offline_script_rejects_research_launch_before_creating_a_run(tmp_path, monkeypatch):
    from pathlib import Path
    from runpy import run_path
    import sys
    main = run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify.py"))["main"]
    monkeypatch.setitem(main.__globals__, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify.py", "--task", "wukong", "--mode", "loop"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())
