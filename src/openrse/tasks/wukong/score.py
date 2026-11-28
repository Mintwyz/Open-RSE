"""Score WuKong on the full public MovieLens validation split."""

from openrse.tasks.autorse.scores import auc, validation_arrays


def score(predictions, truth):
    with validation_arrays(predictions, truth) as (p, _, labels):
        return {"auc": auc(labels, p["scores"])}
