"""EvoRec model rounds and evidence-backed skill evolution on OpenRSE."""

from dataclasses import replace
from difflib import unified_diff
from itertools import islice
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import Field, model_validator

from openrse.contracts import Contract, DistilledExperience, MemoryDraft, ProposalBatch, ResearchInsight
from openrse.evolution.methods.updates import ContextMemoryUpdater, publish
from openrse.execution.methods.common import safe_diagnostic
from openrse.execution.methods.implementation import ImplementAndCheckMethod
from openrse.proposal.interfaces import complete, proposal_response


SKILL_INTERVAL = 5
SKILL_SIMILARITY = 0.6
SKILL_LIBRARY = "evorec_skills"


class Skill(Contract):
    name: str = Field(min_length=1, max_length=120)
    category: Literal["research", "engineering", "diagnosis"]
    scope: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=1800)
    evidence: list[str] = Field(min_length=1)


class SkillBatch(Contract):
    skills: list[Skill] = Field(max_length=8)


def register_methods(registry):
    registry.register("generate_proposals", "evorec_research", EvoRecResearch,
                      description="Generate a research hypothesis from literature, trajectories and applicable skills.")
    registry.register("implement_and_check", "evorec_code", EvoRecImplementation,
                      description="Use applicable engineering and diagnosis skills in the coding agent.")
    registry.register("distill_experience", "evorec_periodic_skills", EvoRecDistiller,
                      description="Record every model round and distill skill candidates every five rounds.")
    registry.register("apply_update", "evorec_skill_library", EvoRecUpdater,
                      description="Persist trajectories and merge, refine or create skill entries.")


def history(ctx):
    rows = []
    for memory in ctx.memories:
        try:
            entry = json.loads(memory.fact)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("kind") == "evorec_trajectory":
            rows.append({**entry, "memory_id": memory.memory_id})
    return rows


def library(ctx):
    update = ctx.capabilities.get(SKILL_LIBRARY)
    if update is None:
        return []
    raw = json.loads(update.artifacts["report"].read_text(encoding="utf-8"))
    return [Skill.model_validate(row) for row in raw["skills"]]


def terms(text):
    return set(re.findall(r"\b\w{3,}\b", text.casefold())) - {
        "and", "the", "for", "with", "from", "when", "that", "are", "this", "use",
    }


def relevant_skills(ctx, categories, subject, *, failure=False):
    keywords = terms(subject)
    ranked = []
    for skill in library(ctx):
        if skill.category not in categories:
            continue
        score = len(keywords & terms(skill.scope + " " + skill.name))
        if score or (failure and skill.category == "diagnosis"):
            ranked.append((score, skill))
    return [skill.model_dump(mode="json") for _, skill in sorted(ranked, key=lambda pair: -pair[0])[:4]]


class EvoRecResearch:
    def __init__(self, services):
        self.reasoner = services.reasoner

    def __call__(self, request):
        ctx = request.ctx
        earlier = history(ctx)
        recent = earlier[-2:]
        modules = [" ".join(row["target_module"].casefold().split()) for row in recent]
        repeated = modules[0] if len(modules) == 2 and modules[0] == modules[1] else None
        response = proposal_response(request.count, source=True)

        class ResearchBatch(response):
            @model_validator(mode="after")
            def check_recent_module(self):
                if repeated and any(" ".join(p.change_object.casefold().split()) == repeated for p in self.proposals):
                    raise ValueError("Choose a different target module after two consecutive rounds on the same module")
                return self

        return complete(self.reasoner, "generate_proposals", {
            "goal": ctx.scenario.goal,
            "count": request.count,
            "scope": request.scope.model_dump(mode="json"),
            "knowledge": request.knowledge.model_dump(mode="json"),
            "parent_metrics": ctx.champion.metrics if ctx.champion else {},
            "recent_trajectories": [{k: row[k] for k in (
                "memory_id", "target_module", "hypothesis", "verdict", "metric_delta", "failure",
            )} for row in earlier[-10:]],
            "research_skills": relevant_skills(ctx, {"research"}, " ".join([
                ctx.scenario.goal, *(row["target_module"] for row in recent),
            ])),
            "avoid_module_this_round": repeated,
            "proposal_instructions": (
                "State a motive, target module (change_object), expected gain and observable verification. "
                "Explore beyond preset parameters. Read evidence from both successes and failures. "
                "Use the supplied literature and relevant skills only when their scope fits this task."
            ),
        }, ResearchBatch, ProposalBatch)


class SkillAwareRunner:
    def __init__(self, runner, skills):
        self.runner, self.skills = runner, skills
        self.ledger = getattr(runner, "ledger", None)

    def run(self, task):
        context = dict(task.context)
        facts = dict(context.get("research_context", {}))
        capabilities = dict(facts.get("capabilities", {}))
        capabilities.pop(SKILL_LIBRARY, None)
        facts["capabilities"] = capabilities
        context.update(research_context=facts, applicable_skills=self.skills)
        return self.runner.run(task.model_copy(update={"context": context}))


class EvoRecImplementation(ImplementAndCheckMethod):
    def __call__(self, request):
        skills = relevant_skills(request.ctx, {"engineering", "diagnosis"},
            f"{request.plan.proposal.change_object} {request.plan.proposal.hypothesis}",
            failure=bool(request.retry_feedback))
        return ImplementAndCheckMethod(replace(self.services,
            runner=SkillAwareRunner(self.services.runner, skills)))(request)


def source_diff(parent, candidate, changed):
    lines = []
    for name in sorted(changed):
        files = [root / name for root in (parent, candidate)]
        before, after = [
            path.read_text(encoding="utf-8", errors="replace").splitlines()
            if path.is_file() and path.stat().st_size <= 128_000 else [] for path in files
        ]
        lines.extend(islice(unified_diff(before, after, f"a/{name}", f"b/{name}", n=1), 48))
    return "\n".join(lines)[:3500]


def trajectory(services, request):
    ctx, result = request.ctx, request.evidence.result
    plan = services.store.get(f"execution_plan:{result.experiment_id}")
    proposal = plan["proposal"]
    observation = services.store.get(f"round:{ctx.round_id}:observation", {})
    delta = observation.get("metric_delta")
    gain = delta if ctx.scenario.direction == "max" or delta is None else -delta
    verdict = ("fail" if result.status == "failed" or (gain is not None and gain < 0)
               else "success" if gain is not None and gain > 0 else "neutral")
    last = result.attempts[-1].evidence if result.attempts else {}
    log = last.get("training", {}).get("log") or last.get("failure", {}).get("log")
    tail = ""
    if log and Path(log).is_file():
        with Path(log).open("rb") as stream:
            stream.seek(max(0, Path(log).stat().st_size - 1600))
            tail = stream.read().decode("utf-8", errors="replace")
    return safe_diagnostic(services, {
        "kind": "evorec_trajectory", "round": int(ctx.round_id), "experiment": result.experiment_id,
        "target_module": proposal["change_object"], "hypothesis": proposal["hypothesis"],
        "expected_gain": proposal["expected_impact"], "verdict": verdict, "metric_delta": delta,
        "metrics": dict(result.metrics), "failure": result.error, "training_log": tail,
        "code_diff": source_diff(ctx.champion.artifacts.workspace, result.artifacts.workspace,
                                  observation.get("changed_files", [])),
    })


class EvoRecDistiller:
    def __init__(self, services):
        self.services = services

    def __call__(self, request):
        record = trajectory(self.services, request)
        result = request.evidence.result
        experience = DistilledExperience(memories=[MemoryDraft(fact=json.dumps(record, ensure_ascii=False),
            interpretation=f"Observed HSTU optimization trajectory with verdict {record['verdict']}.",
            recommendation="Use as evidence for a later skill update.",
            conditions=f"Task {request.ctx.scenario.task_id} and protocol {result.protocol_id}")])
        number = record["round"]
        if number % SKILL_INTERVAL:
            return experience

        earlier = [row for row in history(request.ctx)
                   if number - SKILL_INTERVAL < row["round"] < number]
        window = [*earlier, {**record, "memory_id": f"memory-{result.experiment_id}"}]
        # Apply the paper's verdict mix as per-category caps to the latest window.
        batch = [row for verdict, cap in (("success", 3), ("fail", 2), ("neutral", 1))
                 for row in [r for r in window if r["verdict"] == verdict][-cap:]]
        allowed = {row["memory_id"] for row in batch}

        class GroundedSkills(SkillBatch):
            @model_validator(mode="after")
            def check_evidence(self):
                if any(not set(skill.evidence) <= allowed for skill in self.skills):
                    raise ValueError("Every skill must cite memory IDs from this distillation batch")
                return self

        candidates = complete(self.services.reasoner, "evorec_distill_skills", {
            "records": batch,
            "library": [skill.model_dump(mode="json") for skill in library(request.ctx)],
            "instruction": "Distill evidence-backed research, engineering or diagnosis procedures with explicit "
                           "applicability conditions. Cite memory_id values. Preserve regressions and avoid inferring "
                           "causation from a single result. An empty batch is valid if no procedure is supported.",
        }, GroundedSkills, SkillBatch)
        return experience.model_copy(update={"insights": [ResearchInsight(
            kind=SKILL_LIBRARY, content=candidates.model_dump(mode="json"), evidence=sorted(allowed),
        )]})


def closest(skill, options):
    words = terms(skill.name + " " + skill.scope + " " + skill.content)
    candidates = []
    for index, prior in enumerate(options):
        if prior.category != skill.category:
            continue
        previous = terms(prior.name + " " + prior.scope + " " + prior.content)
        similarity = len(words & previous) / max(1, len(words | previous))
        if similarity >= SKILL_SIMILARITY:
            candidates.append((similarity, -index))
    return -max(candidates)[1] if candidates else None


def combine_skill(prior, candidate):
    content = "\n".join(dict.fromkeys([candidate.content, prior.content]))
    return candidate.model_copy(update={"name": prior.name, "content": content[:1800],
        "evidence": list(dict.fromkeys([*prior.evidence, *candidate.evidence]))})


def update_library(existing, proposed):
    merged, operations = [], []
    for candidate in proposed:
        match = closest(candidate, merged)
        if match is None:
            merged.append(candidate)
        else:
            merged[match] = combine_skill(merged[match], candidate)
            operations.append({"operation": "merge", "skill": merged[match].name})
    updated = list(existing)
    for candidate in merged:
        match = closest(candidate, updated)
        if match is None:
            updated.append(candidate)
            operations.append({"operation": "create", "skill": candidate.name})
        else:
            updated[match] = combine_skill(updated[match], candidate)
            operations.append({"operation": "refine", "skill": updated[match].name})
    return updated, operations


class EvoRecUpdater(ContextMemoryUpdater):
    def __call__(self, request):
        skills = [insight for insight in request.experience.insights if insight.kind == SKILL_LIBRARY]
        memory_only = request.experience.model_copy(update={"insights": [
            insight for insight in request.experience.insights if insight.kind != SKILL_LIBRARY]})
        receipt = super().__call__(replace(request, experience=memory_only))
        if not skills:
            return receipt
        batch = SkillBatch.model_validate(skills[0].content)
        updated, operations = update_library(library(request.ctx), batch.skills)
        publication = publish(request, SKILL_LIBRARY, {"round": request.ctx.round_id, "operations": operations,
            "skills": [skill.model_dump(mode="json") for skill in updated]})
        return receipt.model_copy(update={"updates": [*receipt.updates, *publication.updates]})
