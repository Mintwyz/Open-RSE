"""Proposal scope method implementations."""
from __future__ import annotations
from openrse.contracts import ScopeSpec
from openrse.methods import MethodServices
from openrse.proposal.interfaces import ScopeInput


class OpenScopeResolver:
    """Explore freely while retaining every boundary supplied by the task."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: ScopeInput) -> ScopeSpec:
        return ScopeSpec(task_id=request.ctx.scenario.task_id,
                         constraints=list(request.ctx.scenario.constraints), exploration_mode="open")


class ConstrainedScopeResolver:
    """Require and retain an explicit set of task constraints."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: ScopeInput) -> ScopeSpec:
        if not request.ctx.scenario.constraints:
            raise ValueError("Explicitly constrained exploration requires task constraints.")
        return ScopeSpec(task_id=request.ctx.scenario.task_id,
                         constraints=list(request.ctx.scenario.constraints), exploration_mode="constrained")
