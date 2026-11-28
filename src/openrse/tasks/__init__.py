"""Resolve task IDs stored in configs and runs to their concrete adapters."""

from importlib import import_module
from importlib.metadata import entry_points


AUTORSE_ADAPTERS = {
    "tiger": "TigerTaskAdapter",
    "hstu": "HstuTaskAdapter",
    "wukong": "WuKongTaskAdapter",
    "rankmixer": "RankMixerTaskAdapter",
    "intsr": "IntSRTaskAdapter",
    "onetrans": "OneTransTaskAdapter",
}

BUILTIN_TEMPLATES = {
    "tiger": "tiger_beauty.yaml", "hstu": "hstu_beauty.yaml",
    "wukong": "wukong_movielenslatest.yaml", "rankmixer": "rankmixer_criteo5m.yaml",
    "intsr": "intsr_kindle.yaml", "onetrans": "onetrans_kuaisar.yaml",
}


def get_adapter(name: str):
    if name in AUTORSE_ADAPTERS:
        module = import_module(f".{name}.adapter", __name__)
        return getattr(module, AUTORSE_ADAPTERS[name])()
    if name == "movielens":
        from .movielens import MovieLensAdapter
        return MovieLensAdapter()
    if name == "demo":
        from .demo import DemoTaskAdapter
        return DemoTaskAdapter()
    plugins = list(entry_points(group="openrse.task_adapters", name=name))
    if len(plugins) == 1:
        return plugins[0].load()()
    if plugins:
        raise ValueError(f"Multiple installed task adapters named {name}")
    raise ValueError(f"Unknown task adapter: {name}")
