"""OpenRSE adapter for OneTrans on KuaiSAR v2."""

from openrse.tasks.autorse.adapter import PublicTaskAdapter
from . import spec
from .score import score


class OneTransTaskAdapter(PublicTaskAdapter):
    spec = spec
    score = staticmethod(score)
