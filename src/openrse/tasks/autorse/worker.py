"""Shared subprocess lifecycle for the public training and validation workers."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def load_task_spec(worker_file):
    """Load only the sibling spec when invoked from a standalone task interpreter."""
    path = Path(worker_file).resolve().with_name("spec.py")
    loader_spec = importlib.util.spec_from_file_location(
        f"openrse_{path.parent.name}_spec", path
    )
    definition = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(definition)
    return definition


def replace_exact(file, original, replacement):
    code = file.read_text(encoding="utf-8")
    if code.count(original) != 1:
        raise ValueError(f"Pinned upstream entry changed: {file.name}: {original}")
    file.write_text(code.replace(original, replacement), encoding="utf-8")


def from_source():
    return bool(os.environ.get("OPENRSE_CANDIDATE_ROOT"))


def program(script, args, cwd, *, env=None):
    if os.environ.get("OPENRSE_STAGE") == "train" and os.environ.get("OPENRSE_EXECUTION"):
        from .execution_support import launch_arguments
        script, args = launch_arguments(script, args)
    argv = [sys.executable, str(script), *map(str, args)]
    if from_source():
        argv[1:1] = [
            str(Path(__file__).with_name("loaded.py")),
            os.environ["OPENRSE_CANDIDATE_ROOT"],
            os.environ["OPENRSE_LOAD_RECEIPT"],
        ]
    if single_rank_training():
        # The official starters use torchrun even with one GPU. LOCAL_RANK
        # activates their DistributedSampler path; the rank still runs loaded.py.
        env = dict(os.environ if env is None else env)
        env.pop("PYTHONPATH", None)
        # Each job has its own network namespace. Standalone elastic rendezvous
        # advertises the container hostname, which has no DNS in the offline job.
        if env.get("OPENRSE_EXECUTOR") == "local":
            # An ephemeral rendezvous port lets independent local studies share a host.
            rendezvous = ["--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0"]
        else:
            env.update(GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo")
            rendezvous = ["--rdzv-backend=static", "--master-addr=127.0.0.1", "--master-port=29500"]
        prefix = [sys.executable, "-I", "-m", "torch.distributed.run", *rendezvous, "--nnodes=1",
                  "--node-rank=0", "--nproc-per-node=1", "--max-restarts=0"]
        argv = [*prefix, *argv[1:]]
        env["OPENRSE_TRAIN_LAUNCH_ARGV"] = json.dumps(argv)
    subprocess.run(argv, cwd=cwd, env=env, check=True)


def single_rank_training():
    return (from_source() and os.environ.get("OPENRSE_STAGE") == "train"
            and os.environ.get("OPENRSE_SOURCE_PROTOCOL") == "autorse-isolated-v4")


def binary_predictions(labels, scores):
    import numpy as np

    ids = np.arange(len(labels))
    return dict(ids=ids, scores=scores), dict(ids=ids, labels=labels)


def supplementary_hashes(out):
    from .provenance import file_hash

    files = list((out / "preprocessing").rglob("*")) + [out / "rec.pt"]
    return {
        path.relative_to(out).as_posix(): file_hash(path)
        for path in files
        if path.is_file()
    }


def verify_loaded(record, base, task):
    from .provenance import file_hash
    from .source import allowed

    model_paths = {
        "hstu": ["model.py"],
        "rankmixer": ["model"],
        "intsr": ["models"],
        "onetrans": ["models"],
        "wukong": ["fuxictr/model_zoo/WuKong"],
    }
    loaded = record["loaded"]
    if not any(allowed(name, model_paths[task]) for name in loaded):
        raise ValueError(f"No candidate model source loaded for {task}")
    for name, digest in loaded.items():
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()) or file_hash(path) != digest:
            raise ValueError(f"Loaded module identity differs: {name}")


def run(spec, train, evaluate):
    from .provenance import file_hash
    from .settings import validate_settings

    if sys.argv[1] == "isolated-child":
        from .isolated_worker import child

        return child(spec, train, evaluate, *sys.argv[2:])
    stage, manifest_path, source, destination, kind, *execution_path = sys.argv[1:]
    if len(execution_path) > 1:
        raise ValueError("Unexpected worker arguments")
    if execution_path:
        from .execution import read_request
        os.environ["OPENRSE_EXECUTION"] = json.dumps(read_request(execution_path[0]))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("task") != spec.TASK:
        raise ValueError(
            f"Expected {spec.TASK} task manifest, got {manifest.get('task')!r}"
        )
    source = Path(source)
    out = Path(destination)
    raw = json.loads((source / "model.json").read_text(encoding="utf-8"))
    cfg = validate_settings(spec.TASK, spec.SETTINGS, raw, source=manifest.get("source_mode") == "source")
    if manifest.get("source_mode") == "source":
        from .isolated_worker import CandidateFailure, supervise

        try:
            return supervise(spec, stage, manifest, source, out, kind, cfg)
        except CandidateFailure as exc:
            import traceback

            traceback.print_exc()
            raise SystemExit(65) from exc
    os.environ.pop("OPENRSE_CANDIDATE_ROOT", None)
    data = Path(manifest["input"])
    base = out.parent / "task-work/baseline"
    if stage == "train":
        import torch

        if not torch.cuda.is_available():
            raise ValueError(
                "The selected task interpreter requires a CUDA-enabled PyTorch installation"
            )
        base.parent.mkdir(exist_ok=False)
        shutil.copytree(manifest["baseline"], base)
        measurements = train(base, data, out, cfg, kind) or {}
        receipt = dict(kind=kind, settings=cfg, observed={}, steps=None)
        receipt.update(measurements)
        (out / "training.json").write_text(json.dumps(receipt), encoding="utf-8")
    elif stage == "evaluate":
        import numpy as np

        sys.path.insert(0, str(base))
        predictions, truth = evaluate(base, data, out, cfg)
        np.savez(out / "validation.npz", **predictions)
        np.savez(out / "truth.npz", **truth)
        receipt = dict(
            protocol=manifest["protocol_id"],
            kind=kind,
            checkpoint=file_hash(out / "checkpoint.pt"),
            predictions=file_hash(out / "validation.npz"),
            truth=file_hash(out / "truth.npz"),
        )
        (out / "protocol.json").write_text(json.dumps(receipt), encoding="utf-8")
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__ == "__main__":
    # A supervisor submitted before the package split may still launch this exact file.
    from runpy import run_path

    stage, manifest_path, source, destination, kind, *execution_path = sys.argv[1:]
    task = json.loads(Path(manifest_path).read_text(encoding="utf-8")).get("task")
    if task not in ("hstu", "intsr", "onetrans", "rankmixer", "wukong"):
        raise ValueError(f"Unknown legacy AutoRSE worker task: {task!r}")
    run_path(
        str(Path(__file__).resolve().parents[1] / task / "worker.py"),
        run_name="__main__",
    )
