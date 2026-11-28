"""Score HSTU full-catalog top-10 rankings for the public Beauty validation users."""

import numpy as np

from openrse.tasks.autorse.scores import validation_arrays


def score(predictions, truth):
    with validation_arrays(predictions, truth) as (p, t, labels):
        top = p["top"]
        if (
            top.dtype.kind not in "iu"
            or top.shape != (len(labels), 10)
            or (top < 1).any()
            or (top > int(t["items"])).any()
            or (np.diff(np.sort(top), axis=1) == 0).any()
        ):
            raise ValueError("Invalid ranked items")
        gains = (top == labels[:, None]) / np.log2(np.arange(2, 12))
        return {"ndcg_at_10": float(gains.sum(1).mean())}
