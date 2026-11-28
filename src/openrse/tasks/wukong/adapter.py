"""OpenRSE adapter for WuKong on MovieLens Latest."""

from openrse.tasks.autorse.adapter import PublicTaskAdapter
from . import spec
from .score import score


class WuKongTaskAdapter(PublicTaskAdapter):
    supports_short_probe = True
    spec = spec
    score = staticmethod(score)
