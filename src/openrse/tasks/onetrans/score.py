"""Score OneTrans click probabilities on the fixed KuaiSAR validation prefix."""

from openrse.tasks.autorse.scores import auc, validation_arrays


def score(predictions, truth):
    with validation_arrays(predictions, truth) as (p, _, labels):
        return {"auc": auc(labels, p["scores"])}
