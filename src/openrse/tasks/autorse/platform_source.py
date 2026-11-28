"""Apply fixed launch and OS compatibility changes once, before freezing the baseline."""

import os

from .worker import replace_exact


def prepare_platform(task, base):
    if task == 'hstu':
        replace_exact(base / 'common.py', 'return dataset_dir() / "input"',
                      'import os\n    return Path(os.environ["OPENRSE_INPUT"])')
        if os.name == 'nt':
            replace_exact(base / 'train.py', 'num_workers=4,', 'num_workers=0,')
    elif task == 'intsr' and os.name == 'nt':
        from ..intsr.worker import adapt_intsr_windows
        adapt_intsr_windows(base)
    elif task == 'wukong':
        script = base / 'train.py'
        replace_exact(script, 'dataset_dir = DATASETS_ROOT / dataset / "input"',
                      'dataset_dir = Path(os.environ["OPENRSE_INPUT"])')
        replace_exact(script, 'model.fit(train_gen, validation_data=valid_gen, epochs=args.epochs)',
                      '''if os.environ.get("OPENRSE_KIND") == "probe" and not os.environ.get("OPENRSE_EXECUTION"):
        from itertools import islice
        full_train = train_gen
        class ProbeBatches:
            def __len__(self): return min(4, len(full_train))
            def __iter__(self): return islice(iter(full_train), len(self))
        train_gen = ProbeBatches()
        args.epochs = 1
    model.fit(train_gen, validation_data=valid_gen, epochs=args.epochs)
    (result_dir / "steps").write_text(str(model._total_steps))
    feature_map.save(str(result_dir / "inference_features.json"))
    (result_dir / "inference_model.json").write_text(json.dumps(model_params))''')
    from .execution_source import prepare_execution
    prepare_execution(task, base)
