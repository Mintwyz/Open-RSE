import json

import numpy as np
from openrse.evolution.policy import fit, predict
from openrse.tasks.movielens.protocol import run_arrays


def test_ranking_fixture_trains_and_excludes_seen_items(tmp_path):
    train = np.array([[1, 2], [1, 3], [2, 1], [2, 4]])
    valid = np.array([[1, 4], [2, 5]])
    test = np.array([[1, 5], [2, 6]])
    splits = (train, valid, test)
    (tmp_path / "model.json").write_text(
        json.dumps({"rank": 4, "learning_rate": 0.01, "popularity": 0.05})
    )
    for stage in ("train", "evaluate", "test"):
        run_arrays(stage, splits, tmp_path, tmp_path, False)
    assert json.loads((tmp_path / "mechanism.json").read_text())["updates"] > 0
    with np.load(tmp_path / "test.npz") as result:
        for user, items in zip(result["users"], result["top"]):
            assert not set(items).intersection(train[train[:, 0] == user, 1])
            assert not set(items).intersection(valid[valid[:, 0] == user, 1])


def test_learned_policy_orders_actions_by_recorded_gain():
    rows = [
        {"action": {"rank": rank}, "parent_score": score, "gain": gain,
         "protocol": "protocol", "run": f"independent-{score}"}
        for score in (0.01, 0.02)
        for rank, gain in ((8, -0.01), (16, 0.03))
    ]
    model = fit(rows, "protocol")
    assert predict(model, {"rank": 16}, 0.015) > predict(model, {"rank": 8}, 0.015)
