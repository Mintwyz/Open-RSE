"""The public task matrix must exercise its assigned methods in actual formal rounds."""

import json
from pathlib import Path

import pytest

from openrse.methods import build_registry
from openrse.config import load_config
from openrse.contracts import MethodsConfig, TaskPrior
from openrse.store import RunStore
from openrse.runtime.budget import budget_session
from openrse.tasks import AUTORSE_ADAPTERS, acceptance


def task_config(task):
    templates = Path(__file__).resolve().parents[1] / "configs/tasks"
    path, = templates.glob(f"{task}_*.yaml")
    config = load_config(path)
    # Multi-stage ledger fixtures exercise the historical Docker path on every host.
    config.scenario.executor = "docker"
    return config


def wukong_with_prior():
    """Explicit two-phase schedule for shared-ledger and historical-resume tests."""
    config = task_config("wukong")
    config.acceptance.prior = TaskPrior(label="estimate", rounds=1,
                                       methods={"select_proposal": "model_estimate"})
    config.harnesses["select_proposal.model_estimate"] = "direct_llm"
    return config


def paid_fixture_call(store, config):
    """Persist a simulated response through the same phase budget binding as production."""
    if store.get("fixture_payment"):
        return
    with budget_session(store, config.budget) as ledger:
        key = ledger.begin_provider("fixture")
        ledger.end_provider(key, 0.0)
        store.set("fixture_payment", key)


def test_named_prior_main_enforce_one_total_account(tmp_path, monkeypatch):
    from openrse.runtime.budget import BudgetExceeded, call_context
    config = wukong_with_prior()
    config.budget.max_calls = 3
    config.budget.max_calls_per_round = 2
    visited = []

    def run(self):
        visited.append(self.run_dir)
        completed = True
        with RunStore(self.run_dir) as store:
            store.set("config", self.config.model_dump(mode="json"))
            with budget_session(store, self.config.budget) as ledger:
                token = call_context.set({"round": "001"})
                try:
                    for _ in range(2):
                        key = ledger.begin_provider("fixture")
                        ledger.end_provider(key, 0.0)
                except BudgetExceeded as error:
                    assert error.scope == "task_calls"
                    completed = False
                finally:
                    call_context.reset(token)
            summary = {"controller_status": "completed" if completed else "partial",
                       "all_candidates_evaluated": completed,
                       "candidate_experiments": {"evaluated": self.config.budget.max_rounds if completed else 0}}
            store.finish_run(summary)
        return summary

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    root = tmp_path / "named"
    report = acceptance.run_task("wukong", config, root)
    assert len(visited) == 2
    assert report["budget"]["calls"] == report["provider_attempts"] == 3
    assert [phase["budget"]["calls"] for phase in report["phases"]] == [2, 1]
    assert len({phase["budget"]["deadline"] for phase in report["phases"]}) == 1
    assert report["round_budgets"]["estimate:001"]["calls"] == 2
    assert report["round_budgets"]["main:001"]["calls"] == 1
    assert acceptance.resume_task(root)["budget"]["calls"] == 3
    assert len(visited) == 2


def test_api_matrix_resolves_each_assigned_method(tmp_path):
    from openrse.evolution.policy import fit
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(fit([{"protocol": "prepared-fixture", "run": "observed-prior",
        "proposal": {"hypothesis": "Improve regularization", "change_object": "training"},
        "parent_score": 0.4, "gain": 0.01}], "prepared-fixture")))
    paper = tmp_path / "paper.md"
    paper.write_text("Observed feature behavior in the independent study.")
    registry = build_registry()
    assigned = []
    for task in AUTORSE_ADAPTERS:
        plan = acceptance.task_plan(task)
        assigned.extend(plan["assigned_methods"])
        resolved = set()
        for phase in plan["phases"]:
            config = task_config(task)
            config.prepare_root = None
            config.scenario.protocol_id = "prepared-fixture"
            config.scenario.knowledge_paths = [paper]
            config.research_checkpoint = checkpoint
            config.methods = MethodsConfig.model_validate(config.methods.model_dump() | phase["methods"])
            config.harnesses = phase["harnesses"]
            for method in registry.selected(config):
                resolved.update(acceptance._leaves(method, "method_id"))
        assert set(plan["assigned_methods"]) <= resolved
    examples = {method["method_id"] for method in registry.catalog()
                if method["kind"] == "atomic" and method["method_id"] not in {"default", "decoding_plan"}}
    assert len(assigned) == len(set(assigned)) == len(examples) == 28
    assert task_config("intsr").scenario.constraints
    assert set(assigned) == examples


def test_canonical_task_phases_pin_every_model_harness():
    registry = build_registry()
    direct = {"evidence_reasoning", "explicit_search", "learned_generation", "model_estimate",
              "training_plan", "decoding_plan", "feature_plan", "model_plan",
              "hypothesis_analysis", "reflective_summary", "reusable_methods"}
    for task in AUTORSE_ADAPTERS:
        config = task_config(task)
        plan = acceptance.task_plan(task, config)
        preview = acceptance.preview_task(config, plan)
        for planned, phase in zip(plan["phases"], preview["phases"], strict=True):
            expected = {}
            for component in phase["methods"]:
                step = component["step"]
                for method in acceptance._leaves(component, "method_id"):
                    if registry.harnesses.choices(step, method):
                        expected[f"{step}.{method}"] = "direct_llm" if method in direct else "mini_swe"
            assert planned["harnesses"] == expected, (task, phase["label"])
        assert {key for phase in plan["phases"] for key in phase["harnesses"]} == config.harnesses.keys()


def test_named_harness_overrides_reject_unused_keys_without_weakening_standalone_validation():
    config = wukong_with_prior()
    plan = acceptance.task_plan("wukong", config)
    key = "select_proposal.model_estimate"
    assert plan["phases"][0]["harnesses"][key] == "direct_llm"
    assert key not in plan["phases"][1]["harnesses"]
    with pytest.raises(ValueError, match="must target a selected atomic method"):
        build_registry().selected(config)
    config.harnesses["select_proposal.model_estimat"] = "direct_llm"
    with pytest.raises(ValueError, match="select_proposal.model_estimat"):
        acceptance.preview_task(config)


@pytest.mark.parametrize("missing", ["step", "calls", "responses", "candidate", None])
def test_report_requires_formal_run_and_api_evidence(tmp_path, monkeypatch, missing):
    """A stub controller writes real SQLite receipts without a provider or GPU."""
    registry = build_registry()
    config = wukong_with_prior()
    visited = []

    def run(self):
        visited.append(self.config.methods.select_proposal)
        selected = registry.selected(self.config)
        summary = {"controller_status": "completed", "all_candidates_evaluated": missing != "candidate",
                   "candidate_experiments": {"evaluated": self.config.budget.max_rounds}}
        with RunStore(self.run_dir) as store:
            store.set("config", self.config.model_dump(mode="json"))
            store.set("methods", selected)
            with budget_session(store, self.config.budget) as ledger:
                if missing != "calls":
                    key = ledger.begin_provider("example")
                    ledger.end_provider(key, None, 71, "provider_error" if missing == "responses" else "returned")
                    ledger.begin_provider("inflight")
                    ledger.record_call(None)
                else:
                    for tokens in (71, 0, 0):
                        ledger.record_call(None, tokens)
            for method in selected:
                step = method["step"]
                choice = getattr(self.config.methods, step)
                ident = registry.identity(registry.resolve(step, choice))
                for scope in ("000", "001", "001:probe-001-0"):
                    if missing == "step" and step == "build_plan" and scope == "001":
                        continue
                    store.checkpoint(f"step:{scope}:{step}", {"method": ident, "status": "success", "output": {}},
                                     scope[:3], step, {"method": ident, "scope_id": scope})
            store.finish_run(summary)
        return summary

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    target = tmp_path / "new"
    report = acceptance.run_task("wukong", config, target)
    assert report == json.loads((target / "acceptance.json").read_text(encoding="utf-8"))
    assert report["ok"] is (missing is None)
    assert report["execution_complete"] == report["ok"]
    assert report["scope"] == "named_workflow_execution" and report["release_accepted"] is None
    assert report["behavior_evidence"]["downstream_consumption"]=="unverified"
    assert report["atomic_receipts"]==0  # The legacy stub provides parent-step receipts only.
    assert visited == (["model_estimate"] if missing in {"calls", "responses", "candidate"}
                       else ["model_estimate", "probe_screening"])
    assert report["budget"]["tokens"] == 71 * len(visited)
    assert report["provider_responses"] == (0 if missing in {"calls", "responses"} else len(visited))
    if missing == "responses":
        assert report["provider_attempts"] == 2 and report["phases"][0]["status"] == "no_api_response"
    plan = next(m for m in report["instances"] if m["method"] == "training_plan")
    assert plan["execution"] == ("selected_only" if missing == "step" else "step_completed")
    assert all("probe" not in receipt["key"] for receipt in plan["step_receipts"])
    before = list(visited)
    with pytest.raises(ValueError, match="already has output"):
        acceptance.run_task("wukong", config, target)
    assert visited == before
    if missing is None:
        # Simulate an old report left on disk before a phase was resumed and finished.
        report["ok"] = False
        report["phases"][-1].update(status="failed", error_type="KeyboardInterrupt")
        report["instances"][0]["step_receipts"] = []
        report_path = target / "acceptance.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        assert acceptance.refresh_report(target, persist=False)["ok"]
        assert report == json.loads(report_path.read_text(encoding="utf-8"))
        refreshed = acceptance.refresh_report(target)
        assert refreshed["ok"] and refreshed["provider_responses"] == 2
        assert "error_type" not in refreshed["phases"][-1]
        assert refreshed == json.loads((target / "acceptance.json").read_text(encoding="utf-8"))
        assert all(len({(r["phase"], r["key"]) for r in m["step_receipts"]}) == len(m["step_receipts"])
                   for m in refreshed["instances"])
        assert visited == before


def test_phase_failure_preserves_report_with_error_type(tmp_path, monkeypatch):
    def fail(self):
        raise ValueError("private provider text")

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", fail)
    config = task_config("hstu")
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        acceptance.run_task("hstu", config, target)
    report = json.loads((target / "acceptance.json").read_text(encoding="utf-8"))
    assert not report["ok"] and report["observed"] == 0
    assert report["phases"][0]["error_type"] == "ValueError"
    assert "private provider text" not in str(report)
    config.model.backend = "scripted"
    with pytest.raises(ValueError, match="requires the litellm"):
        acceptance.run_task("hstu", config, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_resume_preserves_independent_policy_and_paid_phase(tmp_path, monkeypatch):
    from openrse.tasks.onetrans import verification

    config = task_config("onetrans")
    config.acceptance.prior = TaskPrior(label="independent", rounds=1, methods={"generate_proposals": "explicit_search"})
    config.harnesses["generate_proposals.explicit_search"] = "direct_llm"
    root = tmp_path / "batch"
    config.prepare_root = None
    config.scenario.protocol_id = "fixture"
    visits, policy_calls = [], []
    prepare_loop = verification.prepare_loop

    def counted_hook(*args):
        policy_calls.append(args[2])
        return prepare_loop(*args)

    monkeypatch.setattr(verification, "prepare_loop", counted_hook)

    def run(self):
        cfg = self.config
        visits.append(self.run_dir)
        proposal = "generate_proposals.learned_generation" if self.run_dir == root else "generate_proposals.explicit_search"
        assert cfg.harnesses[proposal] == "direct_llm"
        assert len(set(cfg.harnesses) & {"generate_proposals.learned_generation", "generate_proposals.explicit_search"}) == 1
        with RunStore(self.run_dir) as store:
            if len(visits) == 3:
                assert store.get("budget")["calls"] == 1
                assert store.get("call:" + store.get("fixture_payment"))["status"] == "returned"
            store.set("config", cfg.model_dump(mode="json"))
            store.set("methods", build_registry().selected(cfg))
            paid_fixture_call(store, cfg)
            store.set("research_observations", {"exp-001": {
                "run": self.run_dir.name, "action": {"learning_rate": 0.002}, "protocol": cfg.scenario.protocol_id, "parent_score": 0.5, "gain": 0.1,
            }})
            if len(visits) == 2:
                raise KeyboardInterrupt()
            summary = {"controller_status": "completed", "all_candidates_evaluated": True,
                       "candidate_experiments": {"evaluated": cfg.budget.max_rounds}}
            store.finish_run(summary)
        return summary

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    with pytest.raises(KeyboardInterrupt):
        acceptance.run_task("onetrans", config, root)
    prior = tmp_path / "batch-independent"
    assert visits == [prior, root]
    with RunStore(root) as store:
        saved = store.get("config")
        changed = dict(saved, harnesses=saved["harnesses"] | {"generate_proposals.learned_generation": "mini_swe"})
        store.set("config", changed)
    with pytest.raises(ValueError, match="or harnesses"):
        acceptance.resume_task(root)
    with RunStore(root) as store:
        store.set("config", saved)
    report = acceptance.resume_task(root)
    assert visits == [prior, root, root]
    assert policy_calls == [prior]
    assert [p["status"] for p in report["phases"]] == ["completed", "completed"]
    assert report["provider_responses"] == 2
    assert acceptance.resume_task(root) == report
    assert len(visits) == 3
    request = root / "acceptance.request.json"
    request.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or changed"):
        acceptance.resume_task(root)


def test_interrupted_before_primary_job_journal_uses_same_batch(tmp_path, monkeypatch):
    from openrse.tasks.rankmixer import verification

    config = task_config("rankmixer")
    config.acceptance.prior = TaskPrior(label="independent", rounds=1, methods={})
    root = tmp_path / "same"
    visits, hooks = [], []
    original = verification.prepare_loop

    def hook(*args):
        hooks.append(args[2])
        if len(hooks) == 1:
            raise KeyboardInterrupt
        return original(*args)

    def run(self):
        visits.append(self.run_dir)
        cfg = self.config
        if self.run_dir == root:
            assert cfg.memory_source == tmp_path / "same-independent"
        summary = {"controller_status": "completed", "all_candidates_evaluated": True,
                   "candidate_experiments": {"evaluated": cfg.budget.max_rounds}}
        with RunStore(self.run_dir) as store:
            store.set("config", cfg.model_dump(mode="json"))
            paid_fixture_call(store, cfg)
            store.finish_run(summary)
        return summary

    monkeypatch.setattr(verification, "prepare_loop", hook)
    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    with pytest.raises(KeyboardInterrupt):
        acceptance.run_task("rankmixer", config, root)
    acceptance.resume_task(root)
    assert visits == [tmp_path / "same-independent", root]
    assert hooks[0] == hooks[1]


def test_resume_older_tiger_batch_from_resolved_yaml(tmp_path, monkeypatch):
    from openrse.config import save_config

    root = tmp_path / "legacy"
    visits = []

    def run(self):
        visits.append(self.run_dir)
        summary = {"controller_status": "completed", "all_candidates_evaluated": True,
                   "candidate_experiments": {"evaluated": self.config.budget.max_rounds}}
        with RunStore(self.run_dir) as store:
            store.set("config", self.config.model_dump(mode="json"))
            paid_fixture_call(store, self.config)
            store.finish_run(summary)
        save_config(self.config, self.run_dir / "config.resolved.yaml")
        return summary

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    report = acceptance.run_task("tiger", task_config("tiger"), root)
    del report["request_sha256"]
    del report["budget_contract"]
    (root / "acceptance.request.json").unlink()
    (root / "acceptance.json").write_text(json.dumps(report), encoding="utf-8")
    assert acceptance.resume_task(root)["provider_responses"] == 1
    assert visits == [root]


def test_custom_schedule_drives_run_and_resume_uses_frozen_request(tmp_path, monkeypatch):
    from openrse.runtime.workspace import file_digest

    cfg = wukong_with_prior()
    cfg.methods.select_proposal = "model_estimate"
    cfg.budget.max_rounds = 3
    cfg.acceptance.prior.methods["select_proposal"] = "probe_screening"
    cfg.acceptance.prior.rounds = 2
    root = tmp_path / "custom"
    calls = []

    def run(self):
        assert self.config.acceptance is None
        calls.append((self.config.methods.select_proposal, self.config.budget.max_rounds))
        raise KeyboardInterrupt

    monkeypatch.setattr(acceptance.ResearchOrchestrator, "run", run)
    with pytest.raises(KeyboardInterrupt):
        acceptance.run_task("wukong", cfg, root)
    assert calls == [("probe_screening", 2)]
    request = root / "acceptance.request.json"
    raw = json.loads(request.read_text())
    assert raw["plan"]["phases"][-1]["rounds"] == 3
    # Before YAML schedules, requests already recorded the fully effective phase plan.
    raw["config"].pop("acceptance")
    raw["config"]["scenario"].pop("executor")
    raw["config"]["harnesses"].pop("select_proposal.model_estimate")
    for phase in raw["plan"]["phases"]:
        phase.pop("harnesses")
    raw["plan"]["minimum_main_rounds"] = 1
    raw["plan"]["phases"][-1]["rounds"] = None
    request.write_text(json.dumps(raw))
    report = json.loads((root / "acceptance.json").read_text())
    report["request_sha256"] = file_digest(request)
    (root / "acceptance.json").write_text(json.dumps(report))
    monkeypatch.setattr(acceptance, "task_plan", lambda *args: pytest.fail("replaced a frozen plan"))
    with pytest.raises(KeyboardInterrupt):
        acceptance.resume_task(root)
    assert calls == [("probe_screening", 2)] * 2
