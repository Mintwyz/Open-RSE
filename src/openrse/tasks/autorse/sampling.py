"""Count batches delivered by the pinned map-style training loaders without re-running a sampler."""

import ast
from collections import deque
import hashlib
import inspect
from pathlib import Path
import re
import sys
from weakref import WeakKeyDictionary


BUILDERS = {
    "rankmixer": ("data/dataset.py", "build_dataloader", "data/dataset.py", "CriteoDataset"),
    "onetrans": ("scripts/train_kuaisar.py", "make_loader", "utils/kuaisar_data.py", "KuaiSARHistoryDataset"),
}

TRAINERS = {
    "rankmixer": ("train.py", "train", "train_loader", ("x_num", "x_cat")),
    "onetrans": ("scripts/train_kuaisar.py", "run_epoch", "loader", ("non_seq", "sequence", "seq_mask")),
}


def training_input_path(source, task):
    """Fingerprint the pinned trainer's path up to its first batched model call."""
    path, name, _, _ = TRAINERS[task]
    text = (Path(source) / path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if function is None:
        return None
    calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "model"]
    if not calls:
        return None
    line = min(calls, key=lambda n: n.lineno).end_lineno

    # ast.dump changes between the host and image Python versions. Hash the
    # actual source span with normalized line endings for a portable reference.
    prefix = "\n".join(text.splitlines()[function.lineno - 1:line])
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()


class Epoch:
    def __init__(self, loader, number):
        sampler = loader.sampler
        self.indices = hashlib.sha256()
        self.sizes = hashlib.sha256()
        self.forward_indices = hashlib.sha256()
        self.latest = None
        self.pending = deque()
        self.record = {
            "traversal": number, "sampler_epoch": getattr(sampler, "epoch", None),
            "sampler": type(sampler).__module__ + "." + type(sampler).__qualname__,
            "sampler_seed": getattr(sampler, "seed", None), "sampler_drop_last": getattr(sampler, "drop_last", None),
            "sampler_rank": getattr(sampler, "rank", None), "replicas": getattr(sampler, "num_replicas", None),
            "sampler_shuffle": getattr(sampler, "shuffle", None), "batch_size": loader.batch_size,
            "drop_last": loader.drop_last, "num_workers": loader.num_workers, "dataset_rows": len(loader.dataset),
            "delivered_batches": 0, "delivered_rows": 0, "exhausted": False,
            "training_forward_bound": False, "forward_batches": 0, "forward_rows": 0,
        }

    def dispatch(self, batch):
        import numpy as np

        self.pending.append(np.asarray(batch, dtype="<i8").tobytes())

    def delivered(self):
        batch = self.pending.popleft()
        size = len(batch) // 8
        self.indices.update(batch)
        self.sizes.update(size.to_bytes(8, "little"))
        self.record["delivered_batches"] += 1
        self.record["delivered_rows"] += size
        self.latest = batch

    def bind_model(self, model, training_code, input_names):
        self.record["training_forward_bound"] = True

        def before_forward(module, args):
            # OneTrans re-iterates, skips resume_micro_step, and fetches one batch
            # beyond max_batches. Count these deliveries separately from forwards.
            if self.latest is None or not module.training:
                return
            frame = sys._getframe(1)
            while frame and frame.f_code is not training_code:
                frame = frame.f_back
            if frame and len(args) == len(input_names) and all(
                    hasattr(arg, "shape") and arg.ndim and arg.shape[0] == len(self.latest) // 8 and
                    arg is frame.f_locals.get(key) for arg, key in zip(args, input_names)):
                self.forward_indices.update(self.latest)
                self.record["forward_rows"] += len(self.latest) // 8
                self.record["forward_batches"] += 1
                self.latest = None

        return model.register_forward_pre_hook(before_forward)

    def summary(self):
        return dict(self.record, index_sha256=self.indices.hexdigest(), batch_sizes_sha256=self.sizes.hexdigest(),
                    forward_index_sha256=self.forward_indices.hexdigest() if self.record["training_forward_bound"] else None)


class DeliveredBatches:
    def __init__(self, iterator, epoch):
        self.iterator = iterator
        self.epoch = epoch

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.epoch.record["exhausted"] = True
            raise
        self.epoch.delivered()
        return batch

    def __len__(self):
        return len(self.iterator)


class TrainingOrder:
    def __init__(self, task, source, expected_input_path=None):
        self.task = task
        self.source = Path(source).resolve()
        self.splits = WeakKeyDictionary()
        self.active = WeakKeyDictionary()
        self.epochs = []
        self.unknown = set()
        self.forward_handle = None
        self.expected_input_path = expected_input_path
        self.input_path = None
        if expected_input_path:
            try:
                self.input_path = training_input_path(self.source, task)
            except (SyntaxError, OSError):
                pass

    def classify(self, loader, caller):
        builder, fn, dataset_path, cls = BUILDERS[self.task]
        dataset = type(loader.dataset)
        if (Path(caller.f_code.co_filename).resolve() == self.source / builder
                and caller.f_code.co_name == fn and dataset.__name__ == cls
                and Path(inspect.getfile(dataset)).resolve() == self.source / dataset_path):
            return caller.f_locals.get("split")
        return None

    def bind_forward(self, loader, epoch):
        from torch.nn import Module

        location, function, key, inputs = TRAINERS[self.task]
        frame = sys._getframe(1)
        if self.forward_handle:
            self.forward_handle.remove()
            self.forward_handle = None
        if not self.input_path or self.input_path != self.expected_input_path:
            return
        while frame:
            if (frame.f_code.co_name == function and Path(frame.f_code.co_filename).resolve() == self.source / location
                    and frame.f_locals.get(key) is loader and isinstance(frame.f_locals.get("model"), Module)):
                self.forward_handle = epoch.bind_model(frame.f_locals["model"], frame.f_code, inputs)
                break
            frame = frame.f_back

    def install(self):
        from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, RandomSampler, SequentialSampler, default_collate

        init = DataLoader.__init__
        iterate = DataLoader.__iter__
        batches = BatchSampler.__iter__

        def init_loader(loader, *args, **kwargs):
            init(loader, *args, **kwargs)
            self.splits[loader] = self.classify(loader, sys._getframe(1))

        def batch_indices(sampler):
            # Bind the traversal now, including when the DataLoader prefetches asynchronously.
            epoch = self.active.get(sampler)
            iterator = batches(sampler)
            if epoch is None:
                return iterator

            def observe():
                for batch in iterator:
                    epoch.dispatch(batch)
                    yield batch

            return observe()

        def iter_loader(loader):
            split = self.splits.get(loader)
            if split in {"val", "test"}:
                return iterate(loader)
            if (split != "train" or type(loader) is not DataLoader or not getattr(loader, "in_order", True)
                    or type(loader.batch_sampler) is not BatchSampler or loader.collate_fn is not default_collate
                    or type(loader.sampler) not in (RandomSampler, SequentialSampler, DistributedSampler)):
                self.unknown.add("Unrecognized dataset split, loader, sampler, batch ordering or collation")
                return iterate(loader)
            epoch = Epoch(loader, len(self.epochs) + 1)
            self.epochs.append(epoch)
            self.bind_forward(loader, epoch)
            self.active[loader.batch_sampler] = epoch
            return DeliveredBatches(iterate(loader), epoch)

        DataLoader.__init__, DataLoader.__iter__, BatchSampler.__iter__ = init_loader, iter_loader, batch_indices
        self.originals = (DataLoader, BatchSampler, init, iterate, batches)

    def close(self):
        if self.forward_handle:
            self.forward_handle.remove()
        loader, batch, init, iterate, batches = self.originals
        loader.__init__, loader.__iter__, batch.__iter__ = init, iterate, batches

    def summary(self):
        epochs = [epoch.summary() for epoch in self.epochs]
        observed = any(e["delivered_rows"] for e in epochs)
        return {
            "schema": 1, "task": self.task, "status": ("partial" if self.unknown else "observed") if observed else "unknown",
            "training_input_path_sha256": self.input_path,
            "reference_training_input_path_sha256": self.expected_input_path,
            "forward_basis": "Delivered batch observed on pinned trainer input path and top-level model call; custom preprocessing is unknown.",
            "identity": "zero-based row in frozen train projection; original train row = i + 1 + floor(i / 19)",
            "encoding": "index_sha256 and batch_sizes_sha256 hash little-endian 64-bit integers in delivery order",
            "epochs": epochs, "unknown": sorted(self.unknown) or ([] if observed else ["No recognized training batch delivered"]),
        }


def validate_training_order(record, task, version, view_sha256, source_sha256):
    """Validate persisted provenance; unknown custom orders remain explicitly unknown."""
    order = record.get("sampling")
    launcher = record.get("launcher")
    expected = "torch.distributed.run" if version == "autorse-isolated-v4" else "python"
    if (not isinstance(order, dict) or not isinstance(launcher, dict)
            or order.get("schema") != 1 or order.get("task") != task or order.get("view_sha256") != view_sha256
            or order.get("source_sha256") != source_sha256 or launcher.get("kind") != expected
            or not isinstance(launcher.get("argv"), list) or not launcher["argv"]):
        raise ValueError("Missing or inconsistent training sampler, view, source or launcher")
    endpoint = "--rdzv-endpoint=127.0.0.1:0" if record.get("executor") == "local" else "--master-addr=127.0.0.1"
    if expected == "torch.distributed.run" and (
            launcher.get("rank_environment") != {"RANK":"0", "LOCAL_RANK":"0", "WORLD_SIZE":"1"}
            or not all(s in launcher["argv"] for s in ("torch.distributed.run", "--nproc-per-node=1", endpoint))):
        raise ValueError("Missing actual single-rank torchrun identity")
    epochs = order.get("epochs")
    unknown = order.get("unknown")
    if not isinstance(epochs, list) or not isinstance(unknown, list):
        raise ValueError("Malformed traversal evidence")
    for i, epoch in enumerate(epochs, 1):
        if (not isinstance(epoch, dict) or epoch.get("traversal") != i
                or not isinstance(epoch.get("drop_last"), bool) or not isinstance(epoch.get("exhausted"), bool)
                or not isinstance(epoch.get("sampler"), str) or not epoch["sampler"]
                or any(type(epoch.get(k)) is not int or epoch[k] < 0
                       for k in ("dataset_rows", "delivered_rows", "delivered_batches"))
                or epoch["delivered_batches"] > epoch["delivered_rows"]
                or type(epoch.get("training_forward_bound")) is not bool
                or (epoch.get("training_forward_bound") and (
                    not re.fullmatch("[0-9a-f]{64}", str(order.get("training_input_path_sha256"))) or
                    order.get("training_input_path_sha256") != order.get("reference_training_input_path_sha256")))
                or any(type(epoch.get(used)) is not int or not 0 <= epoch[used] <= epoch[total]
                       for used, total in (("forward_batches","delivered_batches"),("forward_rows","delivered_rows")))
                or (epoch["training_forward_bound"] and not re.fullmatch("[0-9a-f]{64}", str(epoch.get("forward_index_sha256"))))
                or not all(re.fullmatch("[0-9a-f]{64}", str(epoch.get(k))) for k in ("index_sha256", "batch_sizes_sha256"))):
            raise ValueError("Malformed training batch/row counts or order digest")
    delivered = any(e["delivered_rows"] for e in epochs)
    status = ("partial" if unknown else "observed") if delivered else "unknown"
    if order.get("status") != status or (status == "unknown" and not unknown):
        raise ValueError("Incomplete training order was presented as observed")
