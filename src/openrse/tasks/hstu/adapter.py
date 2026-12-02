"""Bind HSTU to shared source execution and retain archived settings checks."""

import json

from openrse.contracts import ResearchFeedback
from openrse.tasks.autorse.adapter import PublicTaskAdapter
from openrse.tasks.autorse.source import differences
from openrse.tasks.autorse.settings import decode_patch
from . import spec
from .score import score


class HstuTaskAdapter(PublicTaskAdapter):
    spec = spec
    score = staticmethod(score)

    @property
    def promotion_margin(self):
        return 0.0001 if self.scenario.execution.validation_split == "probe_select" else 0

    def agent_context(self, scenario):
        context = super().agent_context(scenario)
        if scenario.execution.validation_split == "probe_select":
            context["ranking_trials"] = {
                "training_validation": "probe",
                "ranking_trial_evaluation": "probe",
                "formal_evaluation": "select",
                "instruction": "Keep the native launcher, checkpoint paths and ranking contract intact. "
                               "Use identical initialization and training behavior in both phases.",
            }
        return context

    def read_evaluation(self, artifacts):
        metrics = super().read_evaluation(artifacts)
        if self.scenario.execution.validation_split == "probe_select":
            training = json.loads((artifacts / "training.json").read_text())
            evaluation = json.loads((artifacts / "protocol.json").read_text())
            partition = "probe" if training["kind"] == "probe" else "select"
            if training.get("evaluation_partition") != "probe" or evaluation.get("evaluation_partition") != partition:
                raise ValueError("HSTU evaluation used the wrong user partition")
        return metrics

    def verify_intent(self, request):
        """Retain archived settings-plan validation; source steps use shared observers."""
        current = self.config(request.workspace)
        if request.plan.kind != "baseline":
            parent = request.ctx.champion.artifacts.workspace
            before = self.config(parent)
            if self.source_mode:
                self.validate_changes(parent, request.workspace)
                changed = differences(parent, request.workspace)
                if not changed:
                    raise ValueError("Candidate is identical to the selected parent")
                action = request.plan.proposal.action
                if action and (changed != {"model.json"} or current != before | self.normalize_action(action)):
                    raise ValueError("Candidate settings or source differ from the selected action")
                if changed != {"model.json"}:
                    return ResearchFeedback(kind="intent", summary="Checked candidate against the parent and task source permissions",
                                            values={"changed_files": sorted(changed)})
                if not action:
                    if request.plan.details.changes and current != before | decode_patch(request.plan.details.changes):
                        raise ValueError("Candidate settings differ from the planned configuration")
                    return ResearchFeedback(kind="intent", summary="Observed a source-selected settings change",
                                            values={"before": before, "after": current})
                patch = self.normalize_action(action)
            else:
                patch = request.plan.details.changes
            if current == before or current != before | patch:
                raise ValueError("Candidate settings differ from the selected action")
        return ResearchFeedback(
            kind="intent", summary="Checked effective model settings", values=current
        )

    def verify_mechanism(self, request):
        """Validate legacy parameter-only checkpoints, not source research observations."""
        if self.source_mode:
            raise ValueError("Source mechanism verification uses execution.research_checks")
        training = request.artifacts / "training.json"
        record = json.loads(training.read_text())
        settings = self.config(request.workspace)
        if record.get("observed") != {key: settings[key] for key in self.spec.SETTINGS}:
            raise ValueError("Checkpoint mechanism differs from planned settings")
        return ResearchFeedback(
            kind="mechanism",
            summary="Reloaded checkpoint structure",
            evidence=[str(training)],
            values=record["observed"],
        )
