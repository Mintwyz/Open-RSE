"""Exercise the host source supervisor with a tiny standalone CPU worker."""

import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from openrse.tasks.autorse import isolated_worker, worker
from openrse.tasks.autorse.provenance import input_fingerprint
from openrse.tasks.hstu.adapter import HstuTaskAdapter
from openrse.runtime.workspace import source_digest


def test_host_worker_stages_blind_inputs_and_verifies_runtime(tmp_path, monkeypatch):
    data = tmp_path / "private data"
    sequences = data / "train_sequences"
    sequences.mkdir(parents=True)
    for name, values in {"user_ids": [123], "offsets": [0, 3], "items": [1, 2, 3], "timestamps": [1, 2, 3]}.items():
        np.save(sequences / name, values)
    np.save(data / "catalog", np.arange(1, 11))
    np.save(data / "item_popularity", np.zeros(11))
    (data / "metadata.json").write_text('{"items":10}')
    (data / "validation").mkdir()
    np.save(data / "validation/user_ids", [123])
    np.save(data / "validation/target_items", [9])
    src = tmp_path / "candidate source"
    src.mkdir()
    (src / "model.json").write_text("{}")
    (src / "model.py").write_text("first_item = 9")

    helpers = Path(isolated_worker.__file__).resolve().parents[1]
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(f"""\
        import hashlib, json, os, sys
        from pathlib import Path
        from types import SimpleNamespace
        import numpy as np
        assert "OPENRSE_LOCAL_RUNTIME" not in os.environ and "LOCAL_RANK" not in os.environ
        sys.path.insert(0, {str(helpers)!r})
        from autorse.isolated_worker import child
        def train(base, data, out, cfg, kind):
            assert base.parent == Path.cwd()
            assert np.load(data / "validation/target_items.npy").tolist() == [3]
            (out / "checkpoint.pt").write_bytes(b"tiny fixture weight")
            digest = hashlib.sha256((base / "model.py").read_bytes()).hexdigest()
            Path(os.environ["OPENRSE_LOAD_RECEIPT"]).write_text(json.dumps({{
                "loaded": {{"model.py": digest}}, "optimizer_steps": 1, "parameter_update_observed": True,
            }}))
        def evaluate(base, data, out, cfg):
            import model
            assert (out / "checkpoint.pt").read_bytes() == b"tiny fixture weight"
            assert np.load(data / "validation/target_items.npy").tolist() == [0]
            return {{"ids":[123], "top":[[model.first_item, *range(1,9), 10]]}}, {{}}
        child(SimpleNamespace(TASK="hstu"), train, evaluate, *sys.argv[2:])
    """), encoding="utf-8")
    spec = SimpleNamespace(__file__=str(script.with_name("spec.py")), TASK="hstu")
    identity = {"python": sys.executable, "torch": "fixture", "device": "cpu"}
    monkeypatch.setenv("OPENRSE_EXECUTOR", "local")
    monkeypatch.setenv("OPENRSE_LOCAL_RUNTIME", json.dumps(identity))
    monkeypatch.setenv("LOCAL_RANK", "42")
    monkeypatch.setattr(isolated_worker, "isolation", lambda: pytest.fail("local execution requested Docker"))
    manifest = dict(source_protocol="autorse-isolated-v3", prepared_source=str(src), input=str(data),
                    protocol_id="autorse-isolated-v3/fixture", prepared_sha256=source_digest(src),
                    data_sha256=input_fingerprint(data))
    out = tmp_path / "outputs"
    out.mkdir()
    for stage in ("train", "evaluate"):
        isolated_worker.supervise(spec, stage, manifest, src, out, "formal", {})
    receipt = json.loads((out / "protocol.json").read_text())
    assert receipt["local_runtime"] == identity and receipt["executor"] == "local" and "image_id" not in receipt
    adapter = HstuTaskAdapter()
    adapter.scenario = SimpleNamespace(protocol_id=manifest["protocol_id"], source_mode="source",
                                       executor="local", python=sys.executable)
    assert adapter.read_evaluation(out) == {"ndcg_at_10": 1.0}
    adapter.scenario.executor = "docker"
    with pytest.raises(ValueError, match="runtime"):
        adapter.read_evaluation(out)
    monkeypatch.setenv("OPENRSE_LOCAL_RUNTIME", json.dumps({**identity, "torch": "changed"}))
    with pytest.raises(ValueError, match="different runtime"):
        isolated_worker.supervise(spec, "evaluate", manifest, src, out, "formal", {})


def test_local_v4_launch_preserves_single_rank_without_reserving_a_fixed_port(tmp_path, monkeypatch):
    observed = []
    monkeypatch.setenv("OPENRSE_EXECUTOR", "local")
    monkeypatch.setenv("OPENRSE_STAGE", "train")
    monkeypatch.setenv("OPENRSE_SOURCE_PROTOCOL", "autorse-isolated-v4")
    monkeypatch.setenv("OPENRSE_CANDIDATE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENRSE_LOAD_RECEIPT", str(tmp_path / "loaded.json"))
    monkeypatch.setattr(worker.subprocess, "run", lambda argv, **opts: observed.append((argv, opts)))
    worker.program(tmp_path / "train.py", ["--seed", 2024], tmp_path)
    (argv, options), = observed
    assert argv[:4] == [sys.executable, "-I", "-m", "torch.distributed.run"]
    assert "--rdzv-endpoint=127.0.0.1:0" in argv and "--nproc-per-node=1" in argv
    assert json.loads(options["env"]["OPENRSE_TRAIN_LAUNCH_ARGV"]) == argv
