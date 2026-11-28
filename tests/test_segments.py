import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.contracts import ExperimentPlan, PlanDetails, ProposalSpec, ScenarioSpec
from openrse.execution.segments import diagnose_segments, validate_membership, _subset_score
from openrse.tasks.hstu.adapter import HstuTaskAdapter
from openrse.runtime.workspace import file_digest


HISTORY_GROUPS = '''import json,sys
from pathlib import Path
import numpy as np
p=json.loads(Path(sys.argv[1]).read_text())
public=Path(p['public_metadata'])
assert not np.load(public/'validation/target_items.npy').any()
ids=json.loads(Path(p['row_ids']).read_text())
history=np.load(public/'train_sequences/user_ids.npy')
sizes=np.diff(np.load(public/'train_sequences/offsets.npy'))
lookup=dict(zip(history.tolist(),sizes.tolist()))
groups={'short':[i for i in ids if lookup[i] <= 2], 'long':[i for i in ids if lookup[i] > 2]}
Path(p['output']).write_text(json.dumps({'groups':groups}))
'''


def fixture(tmp_path, program=HISTORY_GROUPS, policy="partition"):
    data = tmp_path / "data"
    (data / "train_sequences").mkdir(parents=True)
    (data / "validation").mkdir()
    (data / "metadata.json").write_text(json.dumps({"items": 100}))
    np.save(data / "catalog.npy", np.arange(101))
    np.save(data / "item_popularity.npy", np.ones(101))
    np.save(data / "train_sequences/user_ids.npy", [10, 20, 30, 40])
    np.save(data / "train_sequences/offsets.npy", [0, 1, 3, 6, 10])
    np.save(data / "train_sequences/items.npy", np.arange(10) + 1)
    np.save(data / "validation/user_ids.npy", [10, 20, 30, 40])
    np.save(data / "validation/target_items.npy", [1, 2, 3, 4])
    artifacts = tmp_path / "attempt/artifacts"
    artifacts.mkdir(parents=True)
    parent = tmp_path / "parent"
    parent.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text("x = 1\n")
    ids = np.array([10, 20, 30, 40])
    top = np.tile(np.arange(11, 21), (4, 1))
    np.savez(parent / "validation.npz", ids=ids, top=top)
    top[0, 0], top[2, 0] = 1, 3
    np.savez(artifacts / "validation.npz", ids=ids, top=top)
    np.savez(artifacts / "truth.npz", ids=ids, labels=[1, 2, 3, 4], items=100)
    scenario = ScenarioSpec(adapter="hstu", repository=source, source_mode="source", python=sys.executable,
                            goal="Improve long-history recommendation", metric="ndcg_at_10", protocol_id="fixture")
    adapter = HstuTaskAdapter()
    adapter.scenario, adapter.manifest = scenario, {"input": str(data), "data_sha256": "frozen"}
    plan = ExperimentPlan(experiment_id="exp-001", round_id="001", parent_id="baseline", protocol_id="fixture",
        proposal=ProposalSpec(proposal_id="p", hypothesis="Improve long histories", change_object="model",
                              expected_impact="higher NDCG", verification="compare history groups"),
        details=PlanDetails(implementation_task="Change attention"))
    champion = SimpleNamespace(protocol_id="fixture", artifacts=SimpleNamespace(
        files={"validation": parent / "validation.npz"}, hashes={"validation": file_digest(parent / "validation.npz")}))
    ctx = SimpleNamespace(scenario=scenario, champion=champion)
    request = SimpleNamespace(ctx=ctx, plan=plan, artifacts=artifacts)
    calls = []

    if program is not None:
        def provide_groups():
            calls.append("task_program")
            return dict(python_source=program, rationale="Test fixed training history groups.", membership_policy=policy)
        adapter.segment_program = provide_groups

    class Reasoner:
        def complete(self, task, payload, model):
            raise AssertionError("Fixed segment diagnostics must not call an LLM")

    services = SimpleNamespace(adapter=adapter, reasoner=Reasoner(), jobs=SimpleNamespace(ledger=None))
    return services, request, calls


def test_task_groups_use_public_history_and_trusted_parent_candidate_scores(tmp_path):
    services, request, calls = fixture(tmp_path)
    before = {p.name: file_digest(p) for p in request.artifacts.iterdir()}
    feedback = diagnose_segments(services, request)
    assert feedback.values["status"] == "available"
    assert feedback.values["coverage"] == 4
    for name in ("short", "long"):
        group = feedback.values["groups"][name]
        assert group["rows"] == 2
        assert group["current"]["metrics"] == {"ndcg_at_10": 0.5}
        assert group["parent"]["metrics"] == {"ndcg_at_10": 0.0}
        assert group["delta"] == {"ndcg_at_10": 0.5}
    assert before == {p.name: file_digest(p) for p in request.artifacts.iterdir()}
    assert diagnose_segments(services, request) == feedback
    assert calls == ["task_program"]


@pytest.mark.parametrize("groups,match", [
    ({"bad": [999]}, "unknown"),
    ({"one": [10, 20], "two": [20, 30, 40]}, "overlap"),
    ({"one": [10, 20]}, "cover"),
    ({"one": [10, 10, 20, 30, 40]}, "duplicate"),
])
def test_generated_invalid_membership_is_rejected(tmp_path, groups, match):
    program = "import json,sys\nfrom pathlib import Path\np=json.loads(Path(sys.argv[1]).read_text())\n" \
              + "Path(p['output']).write_text(" + repr(json.dumps({"groups": groups})) + ")\n"
    services, request, _ = fixture(tmp_path, program)
    with pytest.raises(ValueError, match=match):
        diagnose_segments(services, request)


def test_explicit_overlaps_and_unavailable_metadata(tmp_path):
    ids = np.array([10, 20, 30])
    assert len(validate_membership({"groups": {"one": [10, 20], "two": [20, 30]}}, ids, "overlapping")) == 2
    script = "import json,sys\nfrom pathlib import Path\np=json.loads(Path(sys.argv[1]).read_text())\n" \
             + "Path(p['output']).write_text(json.dumps({'groups':{},'unavailable_reason':'No demographic feature'}))\n"
    services, request, calls = fixture(tmp_path, script)
    feedback = diagnose_segments(services, request)
    assert feedback.values["status"] == "unavailable" and "groups" not in feedback.values
    assert diagnose_segments(services, request) == feedback
    assert len(calls) == 1


@pytest.mark.parametrize("task", ["wukong", "onetrans", "rankmixer"])
def test_single_class_auc_is_unavailable_not_zero(tmp_path, task):
    from importlib import import_module
    score = import_module(f"openrse.tasks.{task}.score").score
    values = _subset_score(score, {"ids": np.arange(4), "scores": np.array([0.1, 0.2, 0.7, 0.8])},
                           {"ids": np.arange(4), "labels": np.array([0, 0, 1, 1])}, np.array([0, 1]), tmp_path, {})
    assert values["status"] == "unavailable" and "metrics" not in values


def test_intsr_group_does_not_silently_change_macro_weights(tmp_path):
    from openrse.tasks.intsr.score import score
    ids = np.arange(4)
    candidates = np.tile(np.arange(1, 101), (4, 1))
    groups = np.array([0, 0, 1, 1])
    prediction = {"ids": ids, "scores": np.tile(np.linspace(1, 0, 100), (4, 1)),
                  "candidates": candidates, "groups": groups}
    truth = {"ids": ids, "labels": candidates[:, 0], "candidates": candidates, "groups": groups}
    missing = _subset_score(score, prediction, truth, np.array([0, 1]), tmp_path / "one", {})
    assert missing["status"] == "unavailable" and "metrics" not in missing
    both = _subset_score(score, prediction, truth, np.array([0, 2]), tmp_path / "both", {})
    assert both["metrics"]["macro_ndcg_at_10"] == 1.0


def test_changed_membership_cannot_reuse_cached_score(tmp_path):
    services, request, calls = fixture(tmp_path)
    diagnose_segments(services, request)
    path = request.artifacts.parent / "segments/membership.json"
    path.write_text(json.dumps({"groups": {"all": [10, 20, 30, 40]}}))
    with pytest.raises(ValueError, match="Cached segment evidence changed"):
        diagnose_segments(services, request)
    assert len(calls) == 1


def test_missing_metadata_does_not_issue_an_unnecessary_model_request(tmp_path):
    services, request, calls = fixture(tmp_path)
    services.adapter.manifest["input"] = str(tmp_path / "missing")
    assert diagnose_segments(services, request).values["status"] == "unavailable"
    assert calls == []


def test_tiger_subset_preserves_fixed_aggregation(tmp_path):
    from openrse.tasks.tiger.adapter import TigerTaskAdapter
    from openrse.tasks.tiger.protocol import RANK_AGGREGATION, rank_metrics
    ids = np.array([1, 2])
    top = np.tile(np.arange(1, 11), (2, 1))
    labels = np.array([1, 2])
    np.savez(tmp_path / "predictions.npz", user_ids=ids, top_items=top)
    np.savez(tmp_path / "truth.npz", user_ids=ids, target_items=labels)
    (tmp_path / "metrics.json").write_text(json.dumps({"score_aggregation": RANK_AGGREGATION}))
    assert TigerTaskAdapter.score(tmp_path / "predictions.npz", tmp_path / "truth.npz") == rank_metrics(top, labels, aggregation=RANK_AGGREGATION)


def test_fixed_groups_survive_candidate_prediction_and_hypothesis_changes(tmp_path):
    import shutil
    services, first, calls = fixture(tmp_path, program=None)
    initial = diagnose_segments(services, first)
    artifacts = tmp_path / "second/artifacts"
    shutil.copytree(first.artifacts, artifacts)
    # This candidate changes every prediction, including all within-row score
    # ranks. Neither predictions nor the hypothesis may change group membership.
    np.savez(artifacts / "validation.npz", ids=[10, 20, 30, 40], top=np.tile(np.arange(1, 11), (4, 1)))
    plan = first.plan.model_copy(deep=True)
    plan.experiment_id, plan.round_id = "exp-002", "002"
    plan.proposal.hypothesis = "Improve a different popularity group"
    second = SimpleNamespace(ctx=first.ctx, plan=plan, artifacts=artifacts)
    result = diagnose_segments(services, second)
    assert calls == []
    assert result.values["definition_id"] == initial.values["definition_id"] == "hstu-fixed-segments-v1"
    assert result.values["membership_sha256"] == initial.values["membership_sha256"]
    membership = json.loads((artifacts.parent / "segments/membership.json").read_text())
    assert membership["groups"] == {"short": [10, 20], "long": [30, 40]}
    assert result.values["groups"]["short"]["current"] != initial.values["groups"]["short"]["current"]


def test_hypothesis_interpretation_receives_verified_fixed_groups(tmp_path):
    from openrse.contracts import ResultAnalysis
    from openrse.execution.methods import HypothesisAnalysisMethod
    services, request, calls = fixture(tmp_path, program=None)
    feedback = diagnose_segments(services, request)
    request.ctx.round_id = "001"
    request.ctx.champion.metrics = {"ndcg_at_10": 0.0}
    request.metrics, request.evidence = {"ndcg_at_10": 0.5}, {}
    services.adapter.analysis_diagnostics = lambda artifacts: {}
    seen = []
    def interpret(task, payload, response):
        seen.append(payload)
        return ResultAnalysis(summary="Group metrics explain the measured effect")
    services.reasoner = SimpleNamespace(complete=interpret)
    HypothesisAnalysisMethod(services)(request)
    assert seen[0]["segment_feedback"] == feedback.model_dump(mode="json")
    assert seen[0]["metrics"] == request.metrics
    assert calls == []


@pytest.mark.parametrize("task", ["wukong", "onetrans", "rankmixer", "intsr"])
def test_other_fixed_task_groups_use_public_features_and_cover_the_population(tmp_path, task):
    from openrse.tasks import get_adapter
    from openrse.tasks.autorse.segment_groups import groups_for
    if task == "wukong":
        (tmp_path / "validation_data.csv").write_text("user_id,rating\na,0\nb,0\nc,0\nc,0\n")
    elif task == "onetrans":
        pl = pytest.importorskip("polars")
        (tmp_path / "processed").mkdir()
        pl.DataFrame({"user_id": [1, 2, 3, 3]}).write_parquet(tmp_path / "processed/samples_val.parquet")
    elif task == "rankmixer":
        (tmp_path / "test").mkdir()
        np.save(tmp_path / "test/numericals.npy", [[1, 2], [3, 4], [np.nan, 4], [np.nan, np.nan]])
    else:
        pd = pytest.importorskip("pandas")
        pd.to_pickle({"rec": pd.DataFrame({"sample_id": [0, 1], "rec_his": [1, 10]}),
                      "src": pd.DataFrame({"sample_id": [2, 3], "rec_his": [2, 20]})}, tmp_path / "requests.pkl")
    program = get_adapter(task).segment_program()
    groups = groups_for(program["task"], tmp_path, np.arange(4))
    assert groups == ({"short": [0, 2], "long": [1, 3]} if task == "intsr" else {"low": [0, 1], "high": [2, 3]})
    validate_membership({"groups": groups}, np.arange(4), program["membership_policy"])
