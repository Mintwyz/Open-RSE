"""Independent self-evolution examples and explicit default composition."""

import json
from openrse.workflow import write_json
from openrse.contracts import (
    CapabilityUpdate,
    DistilledExperience,
    EvidenceBundle,
    MemoryDraft,
    MemoryRecord,
    ResearchFeedback,
    ResearchInsight,
    UpdateReceipt,
)
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.methods import MethodRegistry, MethodServices
from openrse.methods import method_prompt


def result_reference(result):
    directory = result.artifacts.workspace.parent
    if result.attempts and result.attempts[-1].number > 1:
        directory = directory.parent.parent
    return str(directory / "result.json")


def research_check_summary(result):
    """Summarize existing receipts without rechecking or changing experiment validity."""
    evidence = result.attempts[-1].evidence if result.attempts else {}
    rows = [*evidence.get("implementation", {}).get("intent_checks", []),
            *evidence.get("training", {}).get("mechanism_checks", [])]
    # Analysis-only/custom result producers may carry their observations here.
    if result.analysis:
        rows.extend(item.model_dump(mode="json") for item in result.analysis.feedback
                    if item.kind in {"intent", "mechanism"})
    observations = {}
    for row in rows:
        values = row.get("values", {})
        if "status" not in values and "passed" not in values:
            continue
        status = values.get("status")
        if status not in {"passed", "failed", "error", "unavailable"}:
            status = "passed" if values.get("passed") is True else "failed" if values.get("passed") is False else "unverified"
        name, kind = values.get("name", "unnamed"), row.get("kind", "research")
        # The actual attempt receipt takes precedence over a later interpretation.
        observations.setdefault((kind, name), {"name": name, "kind": kind, "status": status,
            "criterion": values.get("criterion"), "evidence": row.get("evidence", []),
            "controls": [{"control": record.get("control"), "status": record.get("status") or (
                "passed" if record.get("passed") is True else "failed" if record.get("passed") is False else "unverified")}
                for record in values.get("records", [])]})
    return {"basic_checks_passed": result.checks_passed,
            "observations": list(observations.values()),
            "method_alignment": evidence.get("method_alignment"),
            "scope": "Basic checks do not certify research observations. Overall observation status takes "
                     "precedence over a passing candidate subrecord. Empty observations mean not assessed."}


class ResultFeedbackEvidence:
    """Select outcome feedback; the result is also the shared measurement envelope."""

    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        result = request.result
        values = {
            "experiment_id": result.experiment_id,
            "status": result.status,
            "checks_passed": result.checks_passed,
            "protocol_id": result.protocol_id,
            "metrics": dict(result.metrics),
            "check_summary": research_check_summary(result),
        }
        if result.analysis is not None:
            values["hypothesis_verdict"] = result.analysis.hypothesis_verdict
            values["analysis_summary"] = result.analysis.summary
            values["diagnostics"] = [f.model_dump(mode="json") for f in result.analysis.feedback if f.kind == "segments"]
        feedback = ResearchFeedback(
            kind="result",
            summary=f"Recorded experiment {result.experiment_id}: {result.status}.",
            evidence=[result_reference(result)],
            values=values,
        )
        return EvidenceBundle(result=result, result_feedback=[feedback])


class ProcessFeedbackEvidence:
    """Select bounded process feedback; carrying result does not select its feedback."""

    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        events = [
            event for event in self.store.events()
            if event["kind"] == "step"
            and event["details"].get("round_id") == request.ctx.round_id
            and event["details"].get("status") in {"failed", "skipped", "success"}
        ][-20:]
        process = []
        for event in events:
            details = event["details"]
            process.append(ResearchFeedback(
                kind="process",
                summary=f"{details.get('step', 'unknown')}: {details['status']}",
                evidence=[f"{self.store.path}#event-{event['sequence']}"],
                values={
                    "step": details.get("step"),
                    "status": details["status"],
                    "scope_id": details.get("details", {}).get("scope_id", request.ctx.round_id),
                    "error_type": details.get("details", {}).get("error_type"),
                    **({"agent_diagnostic": details["details"]["agent_diagnostic"]}
                       if details.get("details", {}).get("agent_diagnostic") is not None else {}),
                },
            ))
        for attempt in request.result.attempts:
            process.append(ResearchFeedback(kind="process", summary=f"{attempt.stage}: {attempt.outcome}",
                evidence=[str(attempt.workspace.parent / "attempt.json")],
                values={"attempt": attempt.number, "source": attempt.code_version, "stage": attempt.stage,
                        "outcome": attempt.outcome, "failure": attempt.evidence.get("failure"),
                        "repository": attempt.evidence.get("repository")}))
        summary = research_check_summary(request.result)
        for observation in summary["observations"]:
            process.append(ResearchFeedback(kind="process",
                summary=f"Research observation {observation['name']}: {observation['status']}",
                evidence=observation["evidence"] or [result_reference(request.result)],
                values={"source": "research_observation", **observation}))
        if summary["method_alignment"]:
            process.append(ResearchFeedback(kind="process", summary="Repository method-alignment assessment.",
                evidence=[result_reference(request.result)],
                values={"source": "method_alignment", **summary["method_alignment"]}))
        terminal = self.store.get(f"round:{request.ctx.round_id}:terminal")
        if terminal and terminal.get("state") == "no_viable_proposal":
            records = [{"reference": ref, "result": self.store.get(ref)}
                       for ref in terminal.get("evidence", [])]
            process.append(ResearchFeedback(kind="process", summary=terminal["reason"],
                evidence=terminal.get("evidence", []),
                values={"screening": terminal, "candidate_records": records}))
        return EvidenceBundle(result=request.result, process=process)


class DefaultEvidenceComposition:
    """Run the two independently selectable feedback methods and merge their fields."""

    def __init__(self, services: MethodServices):
        self.methods = (ResultFeedbackEvidence(services), ProcessFeedbackEvidence(services))

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        return combine_evidence(request, [method(request) for method in self.methods])


class FactsOnlyDistiller:
    """Retain measurements without adding interpretations or recommendations."""

    def __init__(self, services: MethodServices):
        pass

    def __call__(self, request: DistillInput) -> DistilledExperience:
        result = request.evidence.result
        return DistilledExperience(insights=[ResearchInsight(
            kind="experiment_facts",
            content={
                "experiment_id": result.experiment_id,
                "status": result.status,
                "checks_passed": result.checks_passed,
                "protocol_id": result.protocol_id,
                "metrics": dict(result.metrics),
                "check_summary": research_check_summary(result),
            },
            evidence=[result_reference(result)],
            conditions=f"Task {request.ctx.scenario.task_id}; protocol {result.protocol_id}.",
        )])


class ReflectiveSummaryDistiller:
    def __init__(self, services: MethodServices):
        self.reasoner = services.reasoner

    def __call__(self, request: DistillInput) -> DistilledExperience:
        draft = self.reasoner.complete(
            "distill_experience", {**request.evidence.model_dump(mode="json"),
                "check_summary": research_check_summary(request.evidence.result),
                **method_prompt("reflective_summary"), "goal": request.ctx.scenario.goal}, MemoryDraft
        )
        return DistilledExperience(memories=[draft])


class ReusableMethodsDistiller:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: DistillInput) -> DistilledExperience:
        insight = self.services.reasoner.complete("reusable_methods", {
            "evidence": request.evidence.model_dump(mode="json"),
            "check_summary": research_check_summary(request.evidence.result),
            "instruction":"Give an applicable procedure, counterexample and preconditions. "
                "Separate measurements from tentative recommendations. Include procedure, counterexample and "
                "verification in content; do not claim a method transfers without checking its conditions. "
                "Preserve overall observation status, even if the candidate subrecord passed. "
                "Never certify an old experiment by changing a frozen criterion (e.g. peak instead of first-step lr). "
                "A better criterion is a proposed new plan/check version; keep the old observation unresolved. "
                "Describe applicability and validation of that future version separately from measured facts.",
        }, ResearchInsight)
        result = request.evidence.result
        if not insight.conditions or not insight.content.get("procedure"):
            raise ValueError("Reusable method needs conditions and a procedure")
        if request.ctx.scenario.source_mode == "source" and not all(
            insight.content.get(key) for key in ("counterexample", "verification")
        ):
            raise ValueError("Reusable source methods require a counterexample and observable verification")
        return DistilledExperience(insights=[insight.model_copy(update={"kind":"reusable_method",
            "evidence":[result_reference(result)]})])


class ContextMemoryUpdater:
    def __init__(self, services: MethodServices):
        self.store = services.store

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        reusable = [i for i in request.experience.insights if i.kind == "reusable_method"]
        if any(i.kind not in {"reusable_method","experiment_facts"} for i in request.experience.insights):
            raise NotImplementedError(
                "The default context-memory updater does not support insights; "
                "select an apply_update method that handles their kinds."
            )
        drafts = list(request.experience.memories)
        for insight in request.experience.insights:
            if insight.kind == "experiment_facts":
                drafts.append(MemoryDraft(fact=json.dumps(insight.content, sort_keys=True),
                    interpretation="Observed under the recorded protocol", conditions=insight.conditions,
                    recommendation="Use only for comparisons under the same protocol."))
        for insight in reusable:
            drafts.append(MemoryDraft(fact=f"Recorded method in {request.result.experiment_id}",
                interpretation="Tentative procedure from observed experiment",
                conditions=insight.conditions, recommendation=json.dumps(insight.content, ensure_ascii=False)))
        if not drafts:
            raise ValueError("The default context-memory updater requires at least one memory.")
        records = []
        for index, draft in enumerate(drafts):
            suffix = "" if index == 0 else f"-{index + 1}"
            records.append(MemoryRecord(
                **draft.model_dump(),
                memory_id=f"memory-{request.result.experiment_id}{suffix}",
                source_experiment=request.result.experiment_id,
                task_id=request.ctx.scenario.task_id,
                evidence=list(dict.fromkeys([result_reference(request.result), *[
                    ref for row in [*request.evidence.result_feedback, *request.evidence.process]
                    for ref in row.evidence]])),
            ))
        self.store.apply_memory(
            f"evolve-{request.result.experiment_id}",
            [record.model_dump(mode="json") for record in records],
        )
        version = self.store.get("memory_version", 0)
        return UpdateReceipt(
            after_version=version,
            memory_ids=[record.memory_id for record in records],
            updates=[CapabilityUpdate(target="context_memory", version=str(version))],
        )


class SelectionStatisticsUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        from dataclasses import replace
        from openrse.contracts import ExperimentResult
        terminal = self.services.store.get(f"round:{request.ctx.round_id}:terminal", {})
        results = [request.result]
        if terminal.get("state") == "no_viable_proposal":
            results = [ExperimentResult.model_validate(raw) for ref in terminal.get("evidence", [])
                       if ref.startswith("result:") and (raw := self.services.store.get(ref))
                       and raw.get("kind") == "probe" and raw.get("round_id") == request.ctx.round_id]
        rows = self.services.store.get("selection_statistics", {})
        for result in results:
            rows[result.experiment_id] = observation(self.services.store, replace(request, result=result))
        self.services.store.set("selection_statistics", rows)
        groups = {}
        for item in rows.values():
            key = json.dumps([item["protocol"],item["parent"],item["action"]],sort_keys=True)
            group = groups.setdefault(key, {"measured":0,"failed":0,"total_gain":0.0})
            if item["gain"] is None:
                group["failed"] += 1
            else:
                group["measured"] += 1
                group["total_gain"] += item["gain"]
        self.services.store.set("action_statistics",groups)
        return publish(request, "selection_statistics", {"observations":rows,"groups":groups})


class ResearchToolsUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        row = observation(self.services.store, request)
        rule = {"protocol":row["protocol"], "parent":row["parent"],
                "deprioritize":[row["action"]] if row["action"] and row["gain"] is not None
                                and row["gain"] <= 0 else []}
        if request.ctx.scenario.source_mode == "source":
            from openrse.evolution.policy import active_rules
            rules = {entry["id"]: entry for entry in active_rules(self.services, request.ctx)}
            proposal = row["proposal"]
            condition = {"change_object": proposal["change_object"]}
            evidence = [result_reference(request.result)]
            if row["gain"] is not None and row["gain"] <= 0:
                identifier = request.result.experiment_id + "-deprioritize"
                rules[identifier] = {"id": identifier, "kind": "deprioritize", "condition": condition,
                    "evidence": evidence, "reason": "Observed nonpositive gain; deprioritize this direction, do not forbid exploration."}
            if row["gain"] is None:
                identifier = request.result.experiment_id + "-check"
                rules[identifier] = {"id": identifier, "kind": "require_check", "condition": condition,
                    "evidence": evidence, "check": "Before expensive execution, reproduce or rule out the failure "
                    f"recorded in {result_reference(request.result)} for this research direction. "
                    "Record the check and observed result; do not weaken the original hypothesis criterion."}
            rule.update(format_version=2, rules=list(rules.values()),
                        changed=any(key.startswith(request.result.experiment_id + "-") for key in rules),
                        scope="Versioned research rules; no arbitrary tool or harness code generation")
        return publish(request, "research_tools", rule)


class ResearchModelUpdater:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: UpdateInput) -> UpdateReceipt:
        from openrse.evolution.policy import fit, predict
        row = observation(self.services.store, request)
        records = self.services.store.get("research_observations", {})
        records[request.result.experiment_id] = row
        self.services.store.set("research_observations", records)
        history = self.services.config.policy_observations
        from openrse.evolution.policy import read_observations, read_checkpoint
        previous = read_observations(history, row["protocol"]) if history else []
        # Imported observations and resumed local rows must not double count one experiment.
        unique = {}
        for item in [*previous, *records.values()]:
            identity = (item["run"], item.get("experiment") or json.dumps(item, sort_keys=True))
            if identity in unique and unique[identity] != item:
                raise ValueError("Conflicting research observations for the same experiment")
            unique[identity] = item
        valid = [r for r in unique.values() if r["protocol"] == row["protocol"]
                 and r["action"] and r["gain"] is not None]
        train = [r for r in valid if r["run"] != row["run"]]
        holdout = [r for r in valid if r["run"] == row["run"]]
        old = request.ctx.capabilities.get("research_model")
        files = dict(old.artifacts) if old else {}
        report = {"train":len(train), "held_out":len(holdout), "promoted":False,
                  "reason": "Independent training observations and current-run holdout are required"}
        observation_path = request.ctx.run_dir / "policies" / request.result.experiment_id / "observations.json"
        write_json(observation_path, list(unique.values()))
        files["observations"] = observation_path
        # Stable handoff path; versioned capability artifacts above remain immutable.
        write_json(request.ctx.run_dir / "policies" / "observations.json", list(unique.values()))
        if not previous and valid:
            bootstrap_path = request.ctx.run_dir / "policies" / request.result.experiment_id / "bootstrap.json"
            write_json(bootstrap_path, fit(valid, row["protocol"]))
            bootstrap = read_checkpoint(bootstrap_path, row["protocol"])
            files["bootstrap_checkpoint"] = bootstrap_path
            report.update(bootstrap_available=True, bootstrap_training_count=bootstrap["training_count"],
                          bootstrap_activated=True, mode="online_exploration",
                          reason="Current-run observations train an exploratory policy for the next round; independent quality validation is unavailable")
        if train and holdout:
            candidate = fit(train, row["protocol"])
            path = files.get("checkpoint") or self.services.config.research_checkpoint
            incumbent = read_checkpoint(path, row["protocol"]) if path else {"weights":{}}
            if row["run"] in incumbent.get("training_runs", []):
                raise ValueError("Research checkpoint training run overlaps current held-out run")
            def loss(model):
                return sum((predict(model, r.get("proposal") or r["action"], r["parent_score"])-r["gain"])**2
                           for r in holdout)/len(holdout)
            report.update(candidate_loss=loss(candidate), incumbent_loss=loss(incumbent))
            if report["candidate_loss"] < report["incumbent_loss"]:
                checkpoint = request.ctx.run_dir / "policies" / request.result.experiment_id / "model.json"
                write_json(checkpoint,candidate)
                files["checkpoint"] = checkpoint
                report["promoted"] = True
                report["reason"] = "Candidate lowered independent held-out error"
            else:
                report["reason"] = "Candidate did not lower independent held-out error"
        return publish(request, "research_model", report, files)


def observation(store, request):
    result, ctx = request.result, request.ctx
    plan = store.get(f"execution_plan:{result.experiment_id}")
    if not plan or not ctx.champion:
        raise ValueError("Policy update requires an attributed plan and parent")
    score = ctx.champion.metrics[ctx.scenario.metric]
    delta = result.metrics.get(ctx.scenario.metric)
    gain = (None if delta is None or result.status != "success" or not result.checks_passed
            else (delta-score)*(1 if ctx.scenario.direction=="max" else -1))
    action = plan["proposal"].get("action") or plan["details"]["changes"]
    if ctx.scenario.source_mode == "source" and not plan["proposal"].get("action"):
        proposal = plan["proposal"]
        action = ({"source_intervention": proposal["intervention_id"]} if proposal.get("intervention_id")
                  else {"change_object": proposal["change_object"], "hypothesis": proposal["hypothesis"]})
    record = {"run":ctx.run_dir.name,"protocol":result.protocol_id,"parent":ctx.champion.code_version,
            "parent_score":score,"action":action, "experiment":result.experiment_id,
            "source":result.code_version, "gain":gain,"status":result.status}
    if ctx.scenario.source_mode == "source":
        from openrse.evolution.policy import descriptor
        record["proposal"] = descriptor(plan["proposal"])
    return record


def publish(request, target, content, files=None):
    path = request.ctx.run_dir / "policies" / request.result.experiment_id / (target+".json")
    write_json(path,content)
    return UpdateReceipt(after_version=request.ctx.memory_version, updates=[CapabilityUpdate(
        target=target, version=request.result.experiment_id, artifacts={**(files or {}),"report":path})])


# Compatibility aliases name the same explicit composition or individual method.
ResultAndProcessEvidence = DefaultEvidenceComposition
ReflectiveMemoryDistiller = ReflectiveSummaryDistiller


def combine_evidence(request: EvidenceInput, outputs: list[EvidenceBundle]) -> EvidenceBundle:
    for output in outputs:
        if output.result != request.result:
            raise ValueError("Evidence components must preserve the measured experiment result.")
    return EvidenceBundle(
        result=request.result,
        result_feedback=[feedback for output in outputs for feedback in output.result_feedback],
        process=[feedback for output in outputs for feedback in output.process],
    )


def combine_experience(request: DistillInput, outputs: list[DistilledExperience]) -> DistilledExperience:
    return DistilledExperience(
        memories=[memory for output in outputs for memory in output.memories],
        insights=[insight for output in outputs for insight in output.insights],
    )


def combine_updates(request: UpdateInput, outputs: list[UpdateReceipt]) -> UpdateReceipt:
    """Validate all staged outputs before the apply step publishes the capability versions."""
    memory_ids = [memory_id for output in outputs for memory_id in output.memory_ids]
    updates = [update for output in outputs for update in output.updates]
    if len(memory_ids) != len(set(memory_ids)):
        raise ValueError("Composed updates contain duplicate memory IDs.")
    targets = [update.target for update in updates]
    if len(targets) != len(set(targets)):
        raise ValueError("Composed updates contain duplicate capability targets.")
    if any(output.after_version < request.ctx.memory_version for output in outputs):
        raise ValueError("An update component cannot reduce the context-memory version.")
    return UpdateReceipt(
        after_version=max([request.ctx.memory_version, *(output.after_version for output in outputs)]),
        memory_ids=memory_ids,
        updates=updates,
    )


def register_methods(registry: MethodRegistry) -> None:
    registry.set_combiner("select_evidence", combine_evidence)
    registry.set_combiner("distill_experience", combine_experience)
    registry.set_combiner("apply_update", combine_updates)
    registry.register(
        "select_evidence", "result_feedback", ResultFeedbackEvidence,
        description="Measured outcome feedback with result-file provenance.",
    )
    registry.register(
        "select_evidence", "process_feedback", ProcessFeedbackEvidence,
        version="2",
        description="Bounded successful, failed and skipped step/attempt feedback with event provenance.",
    )
    registry.register_composite(
        "select_evidence", "default", ["result_feedback", "process_feedback"], version="2",
        description="Compose the two independent result and process evidence instances.",
    )
    registry.register(
        "distill_experience", "facts_only", FactsOnlyDistiller,
        description="Retain measured facts as ResearchInsight without reflective memory fields.",
    )
    registry.register(
        "distill_experience", "reflective_summary", ReflectiveSummaryDistiller,
        version="2",
        description="Reason over evidence to produce reflective contextual memory.",
    )
    registry.register(
        "distill_experience", "reusable_methods", ReusableMethodsDistiller, version="2",
        description="Typed extension for reusable methods with evidence and applicability validation.",
    )
    registry.register_alias(
        "distill_experience", "default", "reflective_summary", version="2",
        description="Use the reflective_summary instance.",
    )
    registry.register(
        "apply_update", "context_memory", ContextMemoryUpdater,
        description="Persist facts, reflective memories and reusable methods idempotently; reject unknown insight kinds.",
    )
    registry.register(
        "apply_update", "selection_statistics", SelectionStatisticsUpdater, version="2",
        description="Typed extension for attributed outcomes and versioned selection state.",
    )
    registry.register(
        "apply_update", "research_tools", ResearchToolsUpdater, version="2",
        description="Versioned applicable research rules consumed by generation and planning; not arbitrary tool-code generation.",
    )
    registry.register(
        "apply_update", "research_model", ResearchModelUpdater, version="2",
        description="Proposal-feature ridge training with online exploratory bootstrap and optional independent-run validation.",
    )
    registry.register_alias(
        "apply_update", "default", "context_memory", version="2",
        description="Use the context_memory instance.",
    )
