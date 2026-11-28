"""HSTU on Amazon Beauty."""


def __getattr__(name):
    # Retain the original import path without loading controller dependencies in the worker.
    if name == "HstuTaskAdapter":
        from .adapter import HstuTaskAdapter

        return HstuTaskAdapter
    raise AttributeError(name)
