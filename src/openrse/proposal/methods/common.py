"""Proposal common method implementations."""
from __future__ import annotations


def active_rule_content(services, ctx):
    from openrse.evolution.policy import active_rules, record_use
    rules = active_rules(services, ctx)
    record_use(services, ctx, rules, "reasoning_context", delivery="full_rule_content")
    return rules


class ActionMethod:
    def __init__(self, services):
        self.services = services

    def actions(self, request):
        if request.ctx.scenario.interventions:
            return [{"source_intervention": i.intervention_id} for i in request.ctx.scenario.interventions]
        actions = self.services.adapter.actions(request.ctx)
        domain = self.services.config.methods.build_plan.removesuffix("_plan")
        key = getattr(self.services.adapter, "plan_keys", {}).get(domain)
        return [a for a in actions if not key or key in a]


    def apply_rules(self, request, actions):
        from openrse.evolution.policy import prioritize
        return prioritize(self.services, request.ctx, actions, "generate_proposals")
