"""RecHarness state shared by proposal, evolution and the controller."""
import math
from openrse.contracts import ExperimentResult


STATE = "recharness:state"


def utility(result, scenario):
    value = result.metrics[scenario.metric]
    return value if scenario.direction == "max" else -value


def valid(result, ctx):
    value = result.metrics.get(ctx.scenario.metric)
    return (result.kind == "formal" and result.status == "success" and result.checks_passed
            and result.protocol_id == ctx.scenario.protocol_id
            and value is not None and math.isfinite(value)
            and result.parent_code_version == ctx.champion.code_version)


def initial_state(ctx):
    return {"posteriors": {}, "score_history": [utility(ctx.champion, ctx.scenario)],
            "processed_groups": [], "pending": None, "skill": [], "jump_decisions": []}


def research_parent(store, global_parent):
    """A provisional branch may be weaker; the global champion is never replaced."""
    state = store.get(STATE, {})
    pending = state.get("pending")
    return ExperimentResult.model_validate(pending["best"]) if pending else global_parent
