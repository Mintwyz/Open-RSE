"""OpenRSE adapter for IntSR on Amazon Kindle."""

from openrse.tasks.autorse.adapter import PublicTaskAdapter
from . import spec
from .score import score


class IntSRTaskAdapter(PublicTaskAdapter):
    spec = spec
    score = staticmethod(score)

    @staticmethod
    def observation_predictions(path, destination):
        """Expose candidate scores without the scorer's positive-first label ordering."""
        import numpy as np

        with np.load(path, allow_pickle=False) as values:
            order = np.argsort(values["candidates"], axis=1, kind="stable")
            np.savez(destination, ids=values["ids"], groups=values["groups"],
                     candidates=np.take_along_axis(values["candidates"], order, axis=1),
                     scores=np.take_along_axis(values["scores"], order, axis=1))
        return destination
