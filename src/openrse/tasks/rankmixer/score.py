"""Score RankMixer on the ordered Criteo-5M validation split."""

from openrse.tasks.autorse.scores import auc, validation_arrays


def score(predictions, truth):
    with validation_arrays(predictions, truth) as (p, _, labels):
        return {"auc": auc(labels, p["scores"])}
