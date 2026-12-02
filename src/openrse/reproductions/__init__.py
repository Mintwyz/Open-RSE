"""Opt-in integrations of published research methods with the OpenRSE workflow."""

from . import evorec, recrsi


def register_methods(registry):
    recrsi.register_methods(registry)
    evorec.register_methods(registry)
