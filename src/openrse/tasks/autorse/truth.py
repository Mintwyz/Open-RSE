"""Reconstruct the evaluation inputs in a fresh process from the pinned public dataset."""

import json
from pathlib import Path
import sys


def truth(task, data):
    import numpy as np

    if task == "hstu":
        return dict(
            ids=np.load(data / "validation/user_ids.npy"),
            labels=np.load(data / "validation/target_items.npy"),
            items=json.loads((data / "metadata.json").read_text())["items"],
        )
    if task == "intsr":
        import pandas as pd

        candidates, groups = [], []
        for index, name in enumerate(("rec_val", "src_val")):
            frame = pd.read_pickle(data / f"train_data/dataset/{name}.pkl")
            candidates.append(
                np.column_stack(
                    (frame["item_id"].to_numpy(), np.stack(frame["neg_items"]))
                )
            )
            groups.extend([index] * len(frame))
        fixed = np.concatenate(candidates)
        return dict(
            ids=np.arange(len(fixed)),
            labels=fixed[:, 0],
            candidates=fixed,
            groups=groups,
        )
    if task == "rankmixer":
        labels = np.load(data / "val/labels.npy").reshape(-1)
    elif task == "onetrans":
        import polars as pl

        labels = pl.read_parquet(
            data / "processed/samples_val.parquet", columns=["click"], n_rows=204800
        )["click"].to_numpy()
    elif task == "wukong":
        import pandas as pd

        key = json.loads((data / "metadata.json").read_text())["label_column"]
        labels = pd.read_csv(data / "validation_data.csv", usecols=[key])[
            key
        ].to_numpy()
    else:
        raise ValueError(f"Unknown public evaluation protocol: {task}")
    return dict(ids=np.arange(len(labels)), labels=labels)


if __name__ == "__main__":
    import numpy as np

    task, directory, output = sys.argv[1:]
    np.savez(output, **truth(task, Path(directory)))
