import sqlite3

import pytest

from openrse.store import RunStore


def candidate(value=1.0, **changes):
    return {"experiment_id": "e1", "status": "success", "checks_passed": True,
            "kind": "formal", "protocol_id": "v1", "metrics": {"score": value}, **changes}


def test_state_and_read_only_snapshot(tmp_path):
    with RunStore(tmp_path) as store:
        assert store.put_once("run", {"a": 1})
        assert not store.put_once("run", {"a": 2})
        store.record_step("1", "train", "success", {"checkpoint": "model.json"})
    with RunStore(tmp_path, create=False) as reader:
        assert reader.get("run") == {"a": 1}
        assert reader.snapshot()["events"][0]["details"]["step"] == "train"
        with pytest.raises(RuntimeError, match="read-only"):
            reader.set("x", 3)


def test_memory_idempotency_and_transaction_rollback(tmp_path):
    with RunStore(tmp_path) as store:
        records = [{"memory_id": "m1", "text": "evidence", "status": "tentative"}]
        assert store.apply_memory("u1", records)
        assert not store.apply_memory("u1", records)
        assert store.get("memory_version") == 1
        assert len(store.memories()) == 1
        with pytest.raises(sqlite3.IntegrityError):
            store.apply_memory("u2", [{"memory_id": "m2"}, {"memory_id": "m1"}])
        assert store.get("memory_version") == 1
        assert len(store.memories()) == 1
        assert store.apply_memory("u2", [{"memory_id": "m2"}])


@pytest.mark.parametrize("direction,better,worse", [("maximize", 2.0, 0.0), ("minimize", 0.0, 2.0)])
def test_champion_uses_valid_comparable_results(tmp_path, direction, better, worse):
    with RunStore(tmp_path) as store:
        assert store.update_champion(candidate(), direction, "score", "v1")
        assert not store.update_champion(candidate(), direction, "score", "v1")
        assert not store.update_champion(candidate(worse), direction, "score", "v1")
        for changes in ({"status": "failed"}, {"checks_passed": False}, {"kind": "probe"},
                        {"protocol_id": "v2"}, {"metrics": {}}, {"metrics": {"score": float("nan")}}):
            assert not store.update_champion(candidate(better, **changes), direction, "score", "v1")
        assert store.update_champion(candidate(better), direction, "score", "v1")
        assert store.get("champion")["metrics"]["score"] == better


def test_run_lock_blocks_second_controller_but_not_reader(tmp_path):
    with RunStore(tmp_path) as first, RunStore(tmp_path) as second:
        with first.locked():
            with pytest.raises(RuntimeError, match="Another controller"):
                with second.locked():
                    pass
            with RunStore(tmp_path, create=False) as reader:
                assert reader.get("missing") is None
        with second.locked():
            second.set("after", "released")
