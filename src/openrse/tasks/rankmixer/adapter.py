"""OpenRSE adapter for RankMixer on Criteo-5M."""

from openrse.tasks.autorse.adapter import PublicTaskAdapter
from . import spec
from .score import score


class RankMixerTaskAdapter(PublicTaskAdapter):
    spec = spec
    score = staticmethod(score)
