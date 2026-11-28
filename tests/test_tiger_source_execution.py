"""Source-mode TIGER protocol, candidate execution and independent score regression tests."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from openrse.contracts import ScenarioSpec
from openrse.tasks.tiger.adapter import TigerTaskAdapter
from openrse.tasks.tiger.protocol import REVISION, file_hash, input_fingerprint, protocol_id
from openrse.tasks.tiger.source_protocol import dataset_view, rescore
from openrse.runtime.workspace import copy_workspace, source_digest


def tiny_data(root):
    data = root / "input"
    history = data / "train_sequences"
    history.mkdir(parents=True)
    valid = data / "validation"
    valid.mkdir()
    users = np.arange(1, 5, dtype="int32")
    items = np.tile(np.arange(1, 5, dtype="int32"), 4)
    np.save(history / "items.npy", items)
    np.save(history / "timestamps.npy", np.arange(len(items)))
    np.save(history / "offsets.npy", np.arange(0, 17, 4))
    np.save(history / "user_ids.npy", users)
    (history / "metadata.json").write_text("{}")
    np.save(valid / "user_ids.npy", users)
    np.save(valid / "target_items.npy", np.array([5, 6, 7, 8]))
    np.save(data / "item_popularity.npy", np.bincount(items, minlength=40))
    np.save(data / "item_semantic_ids.npy", np.arange(120).reshape(40, 3) % 16)
    np.save(data / "item_embeddings.npy", np.zeros((40, 2)))
    np.save(data / "catalog.npy", np.arange(40))
    (data / "metadata.json").write_text(
        json.dumps({"semantic_codebook_size": 16, "semantic_id_dimensions": 3, "maximum_sequence_length": 4})
    )
    return data


def test_projections_withhold_official_targets_and_scorer_checks_ids(tmp_path):
    data = tiny_data(tmp_path)
    directory = tmp_path / "training"
    directory.mkdir()
    view = dataset_view(data, directory, training=True)
    assert np.load(view / "validation/target_items.npy").tolist() == [4]
    assert np.load(view / "train_sequences/offsets.npy").tolist() == [0, 3, 7, 11, 15]
    directory = tmp_path / "prediction"
    directory.mkdir()
    view = dataset_view(data, directory, training=False)
    assert not (view / "validation/target_items.npy").exists()
    predictions = tmp_path / "validation.npz"
    top = np.tile(np.arange(5, 15), (4, 1))
    np.savez(predictions, top_items=top, user_ids=np.arange(1, 5))
    metrics, _ = rescore(data, predictions)
    assert metrics["ndcg_at_10"] == pytest.approx(np.mean(1 / np.log2(np.arange(2, 6))))
    np.savez(predictions, top_items=top, user_ids=np.arange(4, 0, -1))
    with pytest.raises(ValueError, match="official users"):
        rescore(data, predictions)


@pytest.mark.parametrize("executor", ["local", "docker"])
def test_upstream_candidate_trains_reloads_and_scores_in_both_modes(tmp_path, monkeypatch, capfd, executor):
    """Exercise the pinned algorithm on small inputs. Formal Beauty acceptance is separate."""
    python = os.environ.get("OPENRSE_TIGER_TEST_PYTHON", sys.executable)
    upstream = Path("vendor/AutoRSE/benchmark/tasks/tiger_task/environment/baseline")
    if (
        not upstream.is_dir()
        or subprocess.run([python, "-c", "import torch"], capture_output=True).returncode
    ):
        pytest.skip("needs the pinned upstream source and a PyTorch interpreter")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENRSE_EXECUTOR", executor)
    if executor == "local":
        monkeypatch.setattr(sys, "executable", python)
        monkeypatch.setenv("OPENRSE_LOCAL_RUNTIME", json.dumps({"python": python, "device": "cpu"}))
    data = tiny_data(tmp_path)
    baseline = copy_workspace(upstream, tmp_path / "baseline")
    candidate = copy_workspace(baseline, tmp_path / "candidate")
    common = candidate / "common.py"
    common.write_text(
        common.read_text().replace(
            "config.update(overrides)",
            "config.update(num_layers=1, num_decoder_layers=1, d_model=16, d_ff=32, num_heads=2, d_kv=4)\n    config.update(overrides)",
        )
    )
    checkpoint = tmp_path / "initial.pt"
    manifest = {
        "upstream_revision": REVISION,
        "epochs": 2,
        "seed": 2024,
        "beam": 30,
        "train_batch_size": 2,
        "inference_batch_size": 2,
        "input": str(data),
        "training_mode": "retrain",
        "data_sha256": input_fingerprint(data),
        "source_sha256": source_digest(baseline),
        "protocol_id": f"beauty-retrain-v1/seed2024/beam30/top10/{input_fingerprint(data)}",
    }
    from openrse.tasks.tiger import source_protocol

    from openrse.runtime import isolation

    # Exercise the production process bridge on CPU, translating its container
    # mounts to local paths. The read-only mounts are checked separately.
    def run_local_child(argv, mounts, **kwargs):
        assert executor == "docker"
        paths = {m.guest: m.host for m in mounts}
        data_root = paths["/data/working"].parent
        local_view = data_root / "input"
        if local_view != paths["/data/input"]:
            shutil.copytree(paths["/data/input"], local_view)
        env = {**os.environ, **kwargs["env"], "TIGER_DATA_DIR": str(data_root)}
        if "/calibration.json" in paths:
            env["TIGER_CALIBRATION_FILE"] = str(paths["/calibration.json"])
        conf = paths["/recipe.json"]
        recipe = json.loads(conf.read_text())
        if "input" in recipe:
            recipe["input"] = str(local_view)
        if "checkpoint" in recipe:
            recipe["checkpoint"] = str(paths[recipe["checkpoint"]])
        conf.write_text(json.dumps(recipe))
        paths["python"] = python
        paths["/runtime/openrse/tasks/tiger/source_protocol.py"] = paths["/runtime"] / "openrse/tasks/tiger/source_protocol.py"
        return subprocess.run([str(paths.get(arg, arg)) for arg in argv],
                              cwd=paths["/source"], env=env, check=True)

    monkeypatch.setattr(isolation, "run_isolated", run_local_child)
    path = tmp_path / "task.json"
    for mode in ("retrain", "fixed_checkpoint"):
        if mode == "fixed_checkpoint":
            decoder = candidate / "evaluate.py"
            decoder.write_text(
                decoder.read_text().replace(
                    "    return output\n\n\ndef metrics(",
                    "    return output[:, ::-1].copy()\n\n\ndef metrics(",
                )
            )
        path.write_text(json.dumps(manifest))
        scenario = ScenarioSpec(
            adapter="tiger",
            repository=baseline,
            task_manifest=path,
            python=python,
            executor=executor,
            source_mode="source",
            training_mode=mode,
            editable_paths=["common.py", "evaluate.py"],
            metric="ndcg_at_10",
            direction="max",
            protocol_id=protocol_id(manifest, mode),
        )
        adapter = TigerTaskAdapter()
        adapter.inspect(scenario)
        adapter.validate_changes(baseline, candidate)
        out = tmp_path / mode
        kind = "baseline" if mode == "fixed_checkpoint" else "formal"
        for command in (
            adapter.training_command(scenario, None, candidate, out),
            adapter.validation_command(scenario, candidate, out),
        ):
            assert "-I" in command.argv and any(Path(arg).name == "source_protocol.py" for arg in command.argv)
            out.mkdir(exist_ok=True)
            source_protocol.run(
                command.argv[command.argv.index("--stage") + 1], mode, manifest, candidate, out, baseline, kind
            )
        receipt = json.loads((out / "protocol.json").read_text())
        scored = json.loads((out / "metrics.json").read_text())
        if executor == "local":
            assert scored["executor"] == receipt["executor"] == "local"
            assert scored["local_runtime"] == receipt["local_runtime"] == json.loads(os.environ["OPENRSE_LOCAL_RUNTIME"])
        assert scored["kind"] == receipt["kind"] == kind and scored["purpose"] == "formal"
        assert receipt["candidate_source_sha256"] == source_digest(candidate)
        measured = adapter.read_evaluation(out)
        assert measured == rescore(data, out / "validation.npz")[0]
        if mode == "retrain":
            assert receipt["training_loaded"]["executed_changed_lines"]["common.py"]
            assert receipt["optimizer"]["steps"] > 0
            assert receipt["optimizer"]["parameter_update_observed"]
            assert not checkpoint.exists() and "checkpoint" not in manifest
            shutil.copyfile(out / "checkpoint.pt", checkpoint)
            sha = file_hash(checkpoint)
            manifest.pop("training_mode")
            manifest.update(checkpoint=str(checkpoint), checkpoint_sha256=sha, protocol_id=f"beauty-full-validation/beam30/top10/{sha}")
        else:
            assert receipt["checkpoint_sha256"] == sha
            assert json.loads((out / "metrics.json").read_text())["inference_loaded"][
                "executed_changed_lines"
            ]["evaluate.py"]
        report = out / "metrics.json"
        content = json.loads(report.read_text())
        content["metrics"]["ndcg_at_10"] += 1
        report.write_text(json.dumps(content))
        with pytest.raises(ValueError, match="Independent TIGER scores"):
            adapter.read_evaluation(out)

    # Preserve the legacy no-hook path above, then exercise the optional hook with real inference.
    (candidate / "calibrate.py").write_text(
        "import numpy as np\n"
        "def calibrate(input_dir, checkpoint, seed):\n"
        "    assert checkpoint.is_file() and seed == 2024\n"
        "    inner = np.load(input_dir / 'validation/target_items.npy')\n"
        "    assert inner.tolist() == [4]\n"
        "    return {'selection': int(inner[0])}\n"
    )
    decoder = candidate / "evaluate.py"
    decoder.write_text(decoder.read_text().replace(
        "    return output[:, ::-1].copy()",
        "    import os, json\n"
        "    with open(os.environ['TIGER_CALIBRATION_FILE']) as fp:\n"
        "        assert json.load(fp) == {'selection': 4}\n"
        "    return output[:, ::-1].copy()",
    ))
    out = tmp_path / "calibrated"
    out.mkdir()
    requirement = {"experiment_id": "parent", "parameters": {"selection": 4}, "user_count": 2}
    parent_path = tmp_path / "fixed_checkpoint/validation.npz"
    control = {**requirement, "predictions": str(parent_path), "sha256": file_hash(parent_path)}
    source_protocol.run("stage", "fixed_checkpoint", manifest, candidate, out, baseline, "formal",
                        parent_control_requirement=requirement)
    staged = json.loads((out / "protocol.json").read_text())
    assert staged["calibration"]["sha256"] == file_hash(out / "calibration.json")
    assert staged["calibration"]["seconds"] > 0
    assert staged["training_loaded"]["executed_changed_lines"]["calibrate.py"]
    with pytest.raises(ValueError, match="requirement differs"):
        source_protocol.run("evaluate", "fixed_checkpoint", manifest, candidate, out, baseline, "formal")
    source_protocol.run("evaluate", "fixed_checkpoint", manifest, candidate, out, baseline, "formal", parent_control=control)
    assert adapter.read_evaluation(out) == rescore(data, out / "validation.npz")[0]
    checks_path = out / "decoding_preflight.json"
    original = checks_path.read_bytes()
    checks = json.loads(original)
    assert [item["name"] for item in checks["checks"]] == ["decoding", "parent_ranking"]
    assert checks["checks"][-1]["mismatched_users"] == 0
    checks_path.unlink()
    with pytest.raises(ValueError, match="Missing TIGER decoding preflight"):
        adapter.read_evaluation(out)
    checks_path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="preflight digest"):
        adapter.read_evaluation(out)
    checks["checks"].pop()
    checks_path.write_text(json.dumps(checks))
    with pytest.raises(ValueError, match="required checks"):
        adapter.read_evaluation(out)
    checks_path.write_bytes(original)

    # Jobs resumed from a pre-version stage receipt acquire evidence when evaluated now.
    stage_path = out / "protocol.json"
    versioned = stage_path.read_bytes()
    old_stage = dict(staged)
    del old_stage["decoding_preflight_version"], old_stage["parent_control_requirement"]
    stage_path.write_text(json.dumps(old_stage))
    source_protocol.run("evaluate", "fixed_checkpoint", manifest, candidate, out, baseline, "formal", parent_control=control)
    assert adapter.read_evaluation(out) == rescore(data, out / "validation.npz")[0]

    # An old, completed archive has neither a staged marker nor a preflight report.
    metrics_path = out / "metrics.json"
    current_metrics = metrics_path.read_bytes()
    legacy_metrics = json.loads(current_metrics)
    for key in ("decoding_preflight_version", "decoding_preflight_sha256", "parent_predictions_sha256", "parent_control_requirement"):
        del legacy_metrics[key]
    metrics_path.write_text(json.dumps(legacy_metrics))
    checks_path.unlink()
    assert adapter.read_evaluation(out) == rescore(data, out / "validation.npz")[0]
    metrics_path.write_bytes(current_metrics)

    # Running the supervisor as a script preserves the repairable candidate exit code.
    impossible = {**requirement, "user_count": 5}
    stage_path.write_text(json.dumps({**staged, "parent_control_requirement": impossible}))
    command = adapter.validation_command(scenario, candidate, out)
    status = subprocess.run([*command.argv, "--parent-control", json.dumps({**control, **impossible})],
                            cwd=command.cwd, capture_output=True, text=True)
    assert status.returncode == 65 and "requires 5 users" in status.stderr
    stage_path.write_bytes(versioned)
    (out / "calibration.json").write_text('{}')
    with pytest.raises(ValueError, match="Frozen TIGER calibration"):
        adapter.read_evaluation(out)
    with pytest.raises(ValueError, match="Frozen TIGER calibration"):
        source_protocol.run("evaluate", "fixed_checkpoint", manifest, candidate, out, baseline, "formal", parent_control=control)

    # A real candidate swallows the exception and returns otherwise legal
    # rankings. The trusted preflight still terminates the formal job with 65.
    (candidate / "calibrate.py").unlink()
    decoder.write_text(decoder.read_text().replace(
        "    import os, json\n    with open(os.environ['TIGER_CALIBRATION_FILE']) as fp:\n"
        "        assert json.load(fp) == {'selection': 4}",
        "    try:\n"
        "        model.generate(input_ids=input_ids.to(device), attention_mask=attention.to(device), num_beams=30)\n"
        "    except ValueError:\n"
        "        pass",
    ))
    rejected = tmp_path / "excess_generation"
    rejected.mkdir()
    source_protocol.run("stage", "fixed_checkpoint", manifest, candidate, rejected, baseline, "formal")
    command = adapter.validation_command(scenario, candidate, rejected)
    script = command.argv.index(str(Path(source_protocol.__file__).resolve()))
    monkeypatch.setattr(sys, "argv", command.argv[script:])
    capfd.readouterr()
    with pytest.raises(SystemExit) as failed:
        source_protocol.main()
    assert failed.value.code == 65
    assert "TIGER beam budget exceeded" in capfd.readouterr().err
    assert not (rejected / "metrics.json").exists() and not (rejected / "validation.npz").exists()
    checks = json.loads((rejected / "decoding_preflight.json").read_text())["checks"]
    assert len(checks) == 1 and checks[0]["passed"] is False


def test_isolated_tiger_mounts_only_candidate_blind_data_and_private_outputs(tmp_path, monkeypatch):
    from openrse.runtime import isolation
    from openrse.tasks.tiger.source_protocol import launch_child

    source = tmp_path / "candidate"
    private = tmp_path / "private"
    view = private / "input"
    output = private / "output"
    for path in (source, view, output):
        path.mkdir(parents=True, exist_ok=True)
    seen = []

    def inspect(argv, mounts, **kwargs):
        assert kwargs["gpu"] and kwargs["cwd"] == "/source"
        table = {m.guest: m for m in mounts}
        assert set(table) == {"/source", "/runtime", "/data/input", "/recipe.json", "/job", "/data/working"}
        assert all(not m.writable for m in mounts if m.guest not in {"/job", "/data/working"})
        assert table["/data/input"].host == view and table["/source"].host == source
        assert table["/job"].host == output
        assert (table["/runtime"].host / "openrse/tasks/tiger/source_protocol.py").is_file()
        assert not (table["/runtime"].host / "openrse/prompts").exists()
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(isolation, "run_isolated", inspect)
    launch_child("stage", source, view, output, {"epochs": 2})
    assert "train-child" in seen[0]

@pytest.mark.parametrize("stage", ["calibrate", "evaluate"])
def test_optional_inputs_are_isolated_read_only_mounts(tmp_path, monkeypatch, stage):
    from openrse.runtime import isolation
    from openrse.tasks.tiger.source_protocol import launch_child

    private = tmp_path / "private"
    view, scratch, source = private / "input", private / "output", tmp_path / "source"
    for path in (view, scratch, source):
        path.mkdir(parents=True)
    (private / "calibration.json").write_text('{"weight": 0.25}')
    (private / "fixed.pt").write_bytes(b"frozen")

    def inspect(argv, mounts, **kwargs):
        table = {m.guest: m for m in mounts}
        if stage == "calibrate":
            assert table["/fixed.pt"] == isolation.Mount(private / "fixed.pt", "/fixed.pt")
            assert "/calibration.json" not in table
            assert "TIGER_CALIBRATION_FILE" not in kwargs["env"]
        else:
            assert table["/calibration.json"] == isolation.Mount(private / "calibration.json", "/calibration.json")
            assert kwargs["env"]["TIGER_CALIBRATION_FILE"] == "/calibration.json"
            assert "/fixed.pt" not in table
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(isolation, "run_isolated", inspect)
    launch_child(stage, source, view, scratch, {})


@pytest.mark.parametrize("payload", ["[]", '{"x": NaN}', "bad json"])
def test_calibration_rejects_invalid_result(tmp_path, payload):
    from openrse.tasks.tiger.source_protocol import InvalidCandidate, calibration_parameters

    path = tmp_path / "calibration.json"
    path.write_text(payload)
    with pytest.raises(InvalidCandidate, match="Invalid TIGER calibration"):
        calibration_parameters(path)


@pytest.mark.parametrize(("exit_code","mapped"),[(65,65),(70,65),(125,65),(0,0)])
def test_candidate_exit_status_cannot_impersonate_supervisor(tmp_path,monkeypatch,exit_code,mapped):
    from openrse.runtime import isolation
    from openrse.tasks.tiger.source_protocol import InvalidCandidate,launch_child
    source=tmp_path/"candidate"
    private=tmp_path/"job"
    view=private/"input"
    out=private/"out"
    for p in (source,view,out):
        p.mkdir(parents=True,exist_ok=True)
    def execute_bridge(argv,*args,**kwargs):
        return subprocess.run([sys.executable,"-I","-c",argv[3],sys.executable,"-c",f"raise SystemExit({exit_code})"],check=True)
    monkeypatch.setattr(isolation,"run_isolated",execute_bridge)
    if mapped:
        with pytest.raises(InvalidCandidate):
            launch_child("stage",source,view,out,{})
    else:
        launch_child("stage",source,view,out,{})


def test_tiger_supervisor_failure_does_not_enter_candidate_repair(tmp_path,monkeypatch):
    from openrse.runtime import isolation
    from openrse.tasks.tiger.source_protocol import launch_child
    private=tmp_path/"job"
    private.mkdir()
    def fail(*args,**kwargs):
        raise isolation.IsolationUnavailable("missing pinned image")
    monkeypatch.setattr(isolation,"run_isolated",fail)
    with pytest.raises(isolation.IsolationUnavailable):
        launch_child("stage",tmp_path,private/"input",private/"out",{})

def test_clean_retraining_prepare_needs_no_fixed_assets_or_training(tmp_path,monkeypatch):
    from openrse.config import load_config
    from openrse.tasks.autorse.prepare import validate_prepare_request
    from openrse.tasks.tiger import prepare as tiger_prepare

    cfg=load_config(Path("configs/tasks/tiger_beauty.yaml"))
    cfg.scenario.training_mode="retrain"
    root=tmp_path/"checkout"
    legacy=root/"tasks/tiger_beauty"
    cfg.scenario.repository=legacy/"source"
    cfg.scenario.task_manifest=legacy/"task.json"
    cfg.prepare_root=root
    env=root/"vendor/AutoRSE/benchmark/tasks/tiger_task/environment"
    data=env/"datasets/beauty"
    data.mkdir(parents=True)
    inputs=tiny_data(data)
    (env/"requirements.txt").write_text("torch\nnumpy\n")
    original=env/"baseline"
    original.mkdir()
    for name in ("train.py","evaluate.py","upstream/genrec/modules/t5.py"):
        p=original/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text("# baseline\n")
    # The real entry validates the published Beauty aggregate; use a small pinned
    # dataset in this regression and check the public archive separately.
    monkeypatch.setattr(tiger_prepare,"BEAUTY_INPUT_SHA256",input_fingerprint(inputs))
    def unexpected(*args,**kwargs): pytest.fail("unexpected checkpoint training or data download")
    monkeypatch.setattr(tiger_prepare.subprocess,"run",unexpected)
    monkeypatch.setattr(tiger_prepare,"install_data",unexpected)
    resolved=tiger_prepare.prepare_research(root,env,sys.executable,config=cfg)
    metadata=json.loads(resolved.scenario.task_manifest.read_text())
    assert not (legacy/"tiger.pt").exists() and not (legacy/"task.json").exists()
    assert not (legacy/"training.json").exists() and "checkpoint_sha256" not in metadata
    assert set(p.name for p in legacy.iterdir())=={"retrain-v1"}
    assert resolved.scenario.task_manifest==legacy/"retrain-v1/task.json"
    assert TigerTaskAdapter().inspect(resolved.scenario)["ready"]
    assert not validate_prepare_request(root,"tiger",resolved.scenario)
    # A partially prepared *different* protocol cannot block subsequent retraining.
    (legacy/"training.started.json").write_text("unresolved fixed-weight training")
    tiger_prepare.prepare_research(root,env,sys.executable,config=resolved)
    fixed=resolved.scenario.model_copy(update={"training_mode":"fixed_checkpoint"})
    with pytest.raises(ValueError,match="Fixed decoding"):
        TigerTaskAdapter().inspect(fixed)


def test_source_rank_scores_are_identical_across_order_and_decimal_context():
    from decimal import localcontext
    from openrse.tasks.tiger.protocol import RANK_AGGREGATION, rank_metrics

    ranks = np.tile(np.arange(16), 31) + 1
    top = np.tile(np.arange(1, 11), (len(ranks), 1))
    expected = rank_metrics(top, ranks, aggregation=RANK_AGGREGATION)
    legacy = rank_metrics(top, ranks)
    assert expected == pytest.approx(legacy, abs=1e-15, rel=0)
    with localcontext() as context:
        context.prec = 6
        assert rank_metrics(top[::-1], ranks[::-1], aggregation=RANK_AGGREGATION) == expected
