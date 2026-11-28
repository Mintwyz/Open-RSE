"""Regression tests for independent source editing, blind selection and score alignment."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from openrse.tasks.autorse.isolated_worker import canonical_predictions
from openrse.tasks.autorse.source import changed_lines, check_changes
from openrse.tasks.autorse.views import build_view


def test_new_algorithm_module_requires_the_selected_task_scope(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "model.py").write_text("value = 1\n")
    candidate = tmp_path / "candidate"
    shutil.copytree(parent, candidate)
    path = candidate / "encoders" / "time.py"
    path.parent.mkdir()
    path.write_text("def scale(x):\n    return 2*x\n")
    assert check_changes("hstu", parent, candidate, ["encoders"]) == {
        "encoders/time.py"
    }
    assert changed_lines(parent, candidate) == {"encoders/time.py": [1, 2]}
    with pytest.raises(ValueError, match="writable scope"):
        check_changes("hstu", parent, candidate, ["model.py"])
    (candidate / "evaluate.py").write_text("pass\n")
    with pytest.raises(ValueError, match="writable scope"):
        check_changes("hstu", parent, candidate, ["."])


def test_hstu_inner_selection_uses_train_history_and_inference_omits_targets(tmp_path):
    data = tmp_path / "data"
    seq = data / "train_sequences"
    seq.mkdir(parents=True)
    val = data / "validation"
    val.mkdir()
    users = np.arange(20)
    items = np.arange(60) + 1
    for key, table in [
        ("user_ids", users),
        ("offsets", np.arange(0, 61, 3)),
        ("items", items),
        ("timestamps", items + 2000),
    ]:
        np.save(seq / key, table)
    (data / "metadata.json").write_text("{}")
    np.save(data / "catalog", items)
    np.save(data / "item_popularity", np.zeros(64))
    np.save(val / "user_ids", users)
    np.save(val / "target_items", users + 1000)
    np.save(val / "target_timestamps", users + 3000)
    train = tmp_path / "selection"
    infer = tmp_path / "prediction"
    build_view("hstu", data, train, training=True)
    build_view("hstu", data, infer, training=False)
    assert np.load(train / "validation/target_items.npy").tolist() == [3, 33]
    assert np.load(train / "train_sequences/items.npy").size == 58
    assert np.load(infer / "validation/user_ids.npy").tolist() == users.tolist()
    assert not np.load(infer / "validation/target_items.npy").any()


def test_criteo_candidate_view_only_exposes_features_and_frozen_ids(tmp_path):
    root = tmp_path / "public"
    (root / "val").mkdir(parents=True)
    (root / "train").mkdir()
    (root / "meta.json").write_text("{}")
    for split, n in [("train", 43), ("val", 3)]:
        for name in ("numericals", "categoricals", "labels"):
            np.save(root / split / name, np.arange(n))
    build_view("rankmixer", root, tmp_path / "train", training=True)
    assert np.load(tmp_path / "train/val/labels.npy").tolist() == [0, 20, 40]
    build_view("rankmixer", root, tmp_path / "prediction", training=False)
    assert sorted(p.name for p in (tmp_path / "prediction/test").iterdir()) == [
        "categoricals.npy",
        "numericals.npy",
        "sample_ids.npy",
    ]


def test_intsr_reorders_blinded_scores_only_after_checking_membership(tmp_path):
    truth = {
        "ids": np.arange(2),
        "groups": np.arange(2),
        "candidates": np.array([[9, 3, 6], [4, 1, 2]]),
    }
    sorted_ids = np.sort(truth["candidates"], axis=1)
    raw = tmp_path / "raw.npz"
    target = tmp_path / "checked.npz"
    np.savez(
        raw,
        ids=truth["ids"],
        groups=truth["groups"],
        candidates=sorted_ids,
        scores=sorted_ids * 0.1,
    )
    canonical_predictions("intsr", raw, target, truth)
    with np.load(target) as result:
        np.testing.assert_allclose(result["scores"], truth["candidates"] * 0.1)
    np.savez(
        raw,
        ids=truth["ids"],
        groups=truth["groups"],
        candidates=sorted_ids + 1,
        scores=sorted_ids * 0.1,
    )
    with pytest.raises(ValueError, match="different blinded candidate pool"):
        canonical_predictions("intsr", raw, target, truth)


def test_intsr_cross_task_duplicate_formal_target_never_reaches_trainer(tmp_path):
    pd = pytest.importorskip("pandas")
    public = tmp_path / "public/train_data"
    dataset = public / "dataset"
    vocab = public / "vocab"
    dataset.mkdir(parents=True)
    vocab.mkdir()
    (public / "features").mkdir()
    for key in ("query_vocab", "user_vocab_np", "item_vocab_np", "user_vocab"):
        pd.to_pickle({}, vocab / f"{key}.pkl")
    session = {"pos_items": np.zeros((3, 1), dtype=np.int64)}
    pd.to_pickle(session, vocab / "src_session_vocab_np.pkl")

    def save(key, times):
        table = pd.DataFrame({"user_id": 1, "ts": times, "item_id": times, "rec_his": 0, "src_session_his": 0})
        table.to_pickle(dataset / (key + ".pkl"))

    save("rec_train", [1, 2, 4])
    save("src_train", [1, 2, 3])
    save("src_val", [4])
    save("rec_val", [5])
    view = tmp_path / "view"
    build_view("intsr", public.parent, view, training=True)
    all_rows = pd.concat([pd.read_pickle(path) for path in (view / "train_data/dataset").glob("*.pkl")])
    assert sorted(all_rows["ts"].unique()) == [1, 2, 3]


def test_failed_image_resolution_stops_before_reading_or_running_the_candidate(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from openrse.tasks.autorse import isolated_worker
    from openrse.runtime.isolation import IsolationUnavailable

    def unavailable(_image):
        raise IsolationUnavailable('offline test image missing')

    runner = SimpleNamespace(resolve_image=unavailable, research_image=lambda: 'missing')
    monkeypatch.setattr(isolated_worker, 'isolation', lambda: runner)
    with pytest.raises(IsolationUnavailable, match='image missing'):
        isolated_worker.supervise(SimpleNamespace(TASK='hstu'), 'train',
                                  {'source_protocol': 'autorse-isolated-v3'}, tmp_path/'unread', tmp_path,'formal', {})
