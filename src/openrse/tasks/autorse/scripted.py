"""Deterministic smoke decisions with traceable candidate changes."""

import json
from pathlib import Path

from openrse.tasks.movielens import RankingDecisions


class ControlledDecisions(RankingDecisions):
    def __init__(self, ledger, adapter):
        super().__init__(ledger)
        self.adapter = adapter

    def complete(self, task, payload, response_type):
        if task == "select_proposal" and payload.get("knowledge", {}).get("memories"):
            memories = payload["knowledge"]["memories"]
            candidates = payload["proposals"]
            # Reuse prior settings when the recorded experiment improved. Otherwise try the alternative.
            for memory in reversed(memories):
                try:
                    procedure = json.loads(memory["recommendation"])
                except (ValueError, TypeError):
                    continue
                if (
                    not isinstance(procedure, dict)
                    or not procedure.get("action")
                    or type(procedure.get("improved")) is not bool
                ):
                    continue
                for candidate in candidates:
                    same = candidate.get("action") == procedure["action"]
                    if same == procedure["improved"]:
                        return response_type(
                            proposal_id=candidate["proposal_id"],
                            rationale=f"Applied memory {memory['memory_id']} from {memory['source_experiment']}",
                        )
        if task == "reusable_methods":
            evidence = payload["evidence"]["result"]
            plan = self.ledger.store.get(f"execution_plan:{evidence['experiment_id']}", {})
            action = plan.get("proposal", {}).get("action") or plan.get("details", {}).get("changes", {})
            delta = next(
                (
                    f["values"]["metric_delta"]
                    for f in (evidence.get("analysis") or {}).get("feedback", [])
                    if f["kind"] == "effect"
                ),
                None,
            )
            return response_type(
                kind="reusable_method",
                conditions=evidence["protocol_id"],
                content={
                    "procedure": "Reuse a measured improving setting; otherwise try a different setting.",
                    "counterexample": "An unmeasured or incompatible run gives no setting preference.",
                    "action": action,
                    "improved": delta > 0 if delta is not None and evidence["status"] == "success" else None,
                },
            )
        if task == "generate_proposals":
            self.ledger.check()
            workspace = Path(payload["champion"]["artifacts"]["workspace"])
            actions = self.adapter.actions_for(workspace)
            if len(actions) < payload["count"]:
                raise ValueError("Requested more scripted proposals than the task's available actions")
            return response_type(proposals=[
                dict(proposal_id=f"setting-{index}", change_object="model.json",
                     action=action, hypothesis=f"Test {action} against the parent settings",
                     expected_impact="Unmeasured", verification="Compare fixed public validation metrics")
                for index, action in enumerate(actions[:payload["count"]], 1)
            ])
        if task == "build_plan":
            action = payload["proposal"]["action"]
            return response_type(
                implementation_task=f"Apply the single declared change {action}",
                changes=action,
                checks=["Verify allowed change and score public validation"],
            )
        if task == "distill_experience":
            result = payload["result"]
            return response_type(
                fact=f"{result['experiment_id']}: {result['status']}, metrics={result['metrics']}",
                interpretation="One measured comparison",
                recommendation="Recheck with a paired control",
                conditions=f"Fixed protocol {result['protocol_id']}",
            )
        if task == "analyze_result":
            return response_type(
                summary=f"Observed parent difference: {payload['metric_delta']}",
                hypothesis_verdict="inconclusive",
            )
        return super().complete(task, payload, response_type)
