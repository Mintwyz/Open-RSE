"""Inputs for the three required self-evolution steps.

A registered method may compose several distillers or updaters internally. The
workflow still executes each required step once. Updaters receive original
evidence as well as distilled experience, allowing direct statistical updates.
"""

from dataclasses import dataclass
from typing import Protocol

from openrse.contracts import (
    DistilledExperience,
    EvidenceBundle,
    ExperimentResult,
    UpdateReceipt,
)
from openrse.methods import StepInput


@dataclass(frozen=True)
class EvidenceInput(StepInput):
    result: ExperimentResult


@dataclass(frozen=True)
class DistillInput(StepInput):
    evidence: EvidenceBundle


@dataclass(frozen=True)
class UpdateInput(StepInput):
    result: ExperimentResult
    evidence: EvidenceBundle
    experience: DistilledExperience


class EvidenceMethod(Protocol):
    def __call__(self, request: EvidenceInput) -> EvidenceBundle: ...


class DistillationMethod(Protocol):
    """A composite can aggregate memories and insights from several distillers."""

    def __call__(self, request: DistillInput) -> DistilledExperience: ...


class UpdateMethod(Protocol):
    """Own persistent, idempotent updates; reject unsupported experience types.

    Write new artifacts under the experiment's version and expose them through
    the receipt. The apply step publishes the selected versions together.
    """

    def __call__(self, request: UpdateInput) -> UpdateReceipt: ...
