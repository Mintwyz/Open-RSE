"""Proposal common method implementations."""
from __future__ import annotations


def active_rule_content(services, ctx):
    from openrse.evolution.policy import active_rules, record_use
    rules = active_rules(services, ctx)
    record_use(services, ctx, rules, "reasoning_context", delivery="full_rule_content")
    orchestration = ctx.capabilities.get("dualevolve_orchestration")
    if orchestration:
        import json

        report = json.loads(orchestration.artifacts["report"].read_bytes())
        if report["protocol"] == ctx.scenario.protocol_id and report["rules"]:
            guidance = report["rules"]
            services.store.add_event("dualevolve_rules_used", {
                "round_id": ctx.round_id, "version": orchestration.version,
                "rule_ids": [rule["id"] for rule in guidance],
            })
            rules = [*rules, *guidance]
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
