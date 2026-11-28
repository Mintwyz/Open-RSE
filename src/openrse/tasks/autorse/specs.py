"""Catalog assembled from each public task's specification."""

from importlib import import_module

from openrse.tasks import AUTORSE_ADAPTERS

SPECS = {name: import_module(f"openrse.tasks.{name}.spec") for name in AUTORSE_ADAPTERS}
DATASETS = {name: spec.DATASET for name, spec in SPECS.items()}
