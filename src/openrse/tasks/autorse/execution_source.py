"""Attach optional execution-budget iterators to pinned upstream training loops."""

import ast


def prepare_execution(task, base, *, write=True):
    locations = {"hstu": "train.py", "tiger": "train.py", "rankmixer": "train.py", "intsr": "utils/Runner.py",
                 "wukong": "fuxictr/fuxictr/pytorch/models/rank_model.py"}
    if task == "onetrans":
        path = base / "scripts/train_kuaisar.py"
        if not path.is_file():
            return
        text = path.read_text(encoding="utf-8")
        # The upstream trainer already enforces complete optimizer cycles,
        # including gradient accumulation and its hybrid optimizer members.
        if "global_step += step_delta" not in text:
            return
        text = text.replace("for epoch in range(start_epoch, args.epochs + 1):",
                            "for epoch in __import__('execution_support').epochs(range(start_epoch, args.epochs + 1)):")
        text = text.replace("max_batches=args.max_train_batches,",
                            "max_batches=__import__('execution_support').remaining_batches(args.max_train_batches, args.grad_accum),")
        lines = text.splitlines(keepends=True)
        for index in reversed(range(len(lines))):
            if lines[index].strip() == "global_step += step_delta":
                indent = lines[index][:len(lines[index]) - len(lines[index].lstrip())]
                lines.insert(index + 1, indent + "from execution_support import record_updates\n" + indent + "record_updates(step_delta)\n")
        path.write_text("".join(lines), encoding="utf-8")
        return
    path = base / locations[task]
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    edits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        target = ast.unparse(node.target)
        expression = ast.get_source_segment(text, node.iter)
        kind = None
        stage = None
        if task in ("hstu", "tiger"):
            kind = "epochs" if target == "epoch" else "batches" if target in ("(item_ids, timestamps, targets)", "(input_ids, attention, labels)") else None
        elif task == "rankmixer":
            kind = "epochs" if target == "epoch" else "batches" if target == "(step, (x_num, x_cat, labels))" else None
        elif task == "wukong":
            kind = "epochs" if target == "epoch" else "batches" if target == "(batch_index, batch_data)" else None
        elif task == "intsr":
            if target == "epoch" and expression == "range(self.epoch)":
                kind = "epochs"
            elif target == "(step, rec_batch)" and expression == "enumerate(tqdm(self.rec_train_loader))":
                kind = "batches"
            elif target == "epoch" and expression == "range(epochs)":
                kind, stage = "epochs", "task"
            elif target == "(step, batch)" and expression == "enumerate(tqdm(loader))":
                kind, stage = "batches", "task"
        if kind:
            replacement = f"__import__('execution_support').{kind}({expression}" + (f", stage={stage}" if stage else "") + ")"
            edits.append((node.iter.lineno, node.iter.col_offset, node.iter.end_lineno, node.iter.end_col_offset, replacement))
            if task == "wukong" and kind == "batches":
                # A capped epoch can end before FuxiCTR's first scheduled eval.
                # Use its native eval/checkpoint path before fit reloads weights;
                # an already aligned native eval needs no extra invocation.
                end = len(lines[node.end_lineno - 1].rstrip("\r\n"))
                indent = " " * node.col_offset
                cleanup = ("\n" + indent + "__import__('execution_support').finalize(self.eval_step,\n"
                           + indent + "    native_completed=bool(self._total_steps and self._total_steps % self._eval_steps == 0))")
                edits.append((node.end_lineno, end, node.end_lineno, end, cleanup))
    for first, start, last, end, value in sorted(edits, reverse=True):
        lines[first - 1:last] = [lines[first - 1][:start] + value + lines[last - 1][end:]]
    transformed = "".join(lines)
    if write:
        path.write_text(transformed, encoding="utf-8")
    return transformed
