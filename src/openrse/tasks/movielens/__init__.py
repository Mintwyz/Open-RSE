"""Adapter for seeded CPU ranking with configurable latent rank and training-only popularity."""

import hashlib
import json
from pathlib import Path

from openrse.contracts import CommandSpec, ResearchFeedback

ACTIONS = {
    "popularity": [0.0, 0.05, 0.15],
    "rank": [8, 16, 32],
    "learning_rate": [0.01, 0.02, 0.04],
}
PROTOCOL = "movielens100k-positive4-temporal-v1"


class MovieLensAdapter:
    plan_keys = {"feature": "popularity", "model": "rank"}
    action_settings = ACTIONS
    supports_short_probe = True

    def scripted_services(self, ledger):
        from openrse.runtime.agent_runner import FakeAgentRunner
        return RankingDecisions(ledger), FakeAgentRunner(ledger)

    def inspect(self, scenario):
        self.scenario = scenario
        if (scenario.protocol_id, scenario.seed, scenario.metric, scenario.direction) != (
            PROTOCOL,
            2024,
            "ndcg_at_10",
            "max",
        ):
            raise ValueError("MovieLens requires fixed protocol, seed and ranking metric")
        if (
            not scenario.task_manifest
            or hashlib.sha256(scenario.task_manifest.read_bytes()).hexdigest()
            != "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
        ):
            raise ValueError("Supply the original GroupLens ml-100k.zip")
        self.validate_changes(scenario.repository, scenario.repository)
        return {"ready": True, "description": "MovieLens 100K temporal CPU ranking"}

    def validate_changes(self, parent, workspace):
        from openrse.runtime.context import source_snapshot

        if set(source_snapshot(workspace)) != {"model.json"}:
            raise ValueError("Only model.json is editable")
        cfg = json.loads((workspace / "model.json").read_text())
        if (
            set(cfg) != set(ACTIONS)
            or any(type(v) not in (int, float) or v not in ACTIONS[k] for k, v in cfg.items())
            or type(cfg["rank"]) is not int
        ):
            raise ValueError("Candidate outside MovieLens action space")

    def actions(self, ctx):
        cfg = json.loads((ctx.champion.artifacts.workspace / "model.json").read_text())
        return [
            {key: value} for key, values in ACTIONS.items() for value in values if cfg[key] != value
        ]

    def agent_context(self, scenario):
        return {
            "allowed_changes": ACTIONS,
            "file": "model.json",
            "feature": "log training item frequency",
            "model": "user/item embedding dot product, latent dimension rank",
        }

    def knowledge(self, scenario, champion):
        return self.agent_context(scenario)

    def required_artifacts(self):
        return ["checkpoint.npz", "mechanism.json", "evaluation.json"]

    def checks_command(self, scenario, workspace):
        return CommandSpec(argv=[scenario.python, "-m", "json.tool", "model.json"], cwd=workspace)

    def command(self, stage, workspace, artifacts):
        s = self.scenario
        return CommandSpec(
            argv=[
                s.python,
                str(Path(__file__).with_name("protocol.py")),
                stage,
                str(s.task_manifest),
                str(workspace),
                str(artifacts),
            ],
            cwd=workspace,
            timeout_seconds=s.command_timeout,
        )

    def training_command(self, scenario, plan, workspace, artifacts):
        (artifacts / "kind.json").write_text(json.dumps(plan.kind))
        return self.command("train", workspace, artifacts)

    def validation_command(self, scenario, workspace, artifacts):
        cmd = self.command("evaluate", workspace, artifacts)
        if json.loads((artifacts / "kind.json").read_text()) == "probe":
            cmd.argv.append("--subset")
        return cmd

    def read_evaluation(self, artifacts):
        purpose = (
            "probe" if json.loads((artifacts / "kind.json").read_text()) == "probe" else "formal"
        )
        report = json.loads((artifacts / (purpose + ".json")).read_text())
        if report["purpose"] != purpose or report["users"] <= 0:
            raise ValueError("Unexpected evaluation purpose")
        import numpy as np
        from .protocol import split

        train, labels, _ = split(self.scenario.task_manifest)
        if purpose == "probe":
            labels = labels[:64]
        with np.load(artifacts / (purpose + ".npz"), allow_pickle=False) as predictions:
            top = predictions["top"]
            if (
                not np.array_equal(predictions["users"], labels[:, 0])
                or top.shape != (len(labels), 10)
                or top.dtype.kind not in "iu"
                or np.any(top < 1)
                or np.any(top > 1682)
            ):
                raise ValueError("Invalid MovieLens predictions")
            observed = {}
            for u, i in train:
                observed.setdefault(u, set()).add(i)
            if any(
                len(set(row)) != 10 or observed[user].intersection(row)
                for row, user in zip(top, labels[:, 0])
            ):
                raise ValueError("Duplicate or previously seen recommendation")
            hits = top == labels[:, 1, None]
            ndcg = float((hits / np.log2(np.arange(2, 12))).sum(axis=1).mean())
            if (
                report["users"] != len(labels)
                or report["ndcg_at_10"] != ndcg
                or report["recall_at_10"] != float(hits.any(axis=1).mean())
            ):
                raise ValueError("MovieLens report differs from rescored predictions")
        from openrse.workflow import write_json

        write_json(artifacts / "evaluation.json", report | {"protocol": PROTOCOL + "/" + purpose})
        return {k: report[k] for k in ("ndcg_at_10", "recall_at_10")}

    def holdout_command(self, workspace, out):
        return self.command("test", workspace, out)

    def verify_intent(self, request):
        changes = request.plan.details.changes
        current = json.loads((request.workspace / "model.json").read_text())
        parent = request.ctx.champion
        before = (
            json.loads((parent.artifacts.workspace / "model.json").read_text())
            if parent
            else current
        )
        if request.plan.kind != "baseline" and (
            not changes or current != (before | changes) or current == before
        ):
            raise ValueError("Candidate configuration does not implement the requested change")
        return ResearchFeedback(
            kind="intent",
            summary="Checked planned settings against executed configuration.",
            evidence=[str(request.workspace / "model.json")],
            values=current,
        )

    def verify_mechanism(self, request):
        path = request.artifacts / "mechanism.json"
        values = json.loads(path.read_text())
        cfg = json.loads((request.workspace / "model.json").read_text())
        if values["updates"] <= 0 or any(values[k] != cfg[k] for k in ("rank", "popularity")):
            raise ValueError("Training mechanism did not match candidate settings")
        return ResearchFeedback(
            kind="mechanism",
            summary="Measured pairwise updates and active model settings.",
            evidence=[str(path)],
            values=values,
        )


class RankingDecisions:
    """Deterministic responses for offline integration runs with real CPU measurements."""

    def __init__(self, ledger):
        self.ledger = ledger

    def complete(self, task, payload, response_type):
        from openrse.tasks.demo import DemoReasoner

        if task == "build_plan":
            self.ledger.check()
            action = payload["proposal"]["action"]
            return response_type(
                implementation_task=f"Set model.json to apply {action}",
                changes=action,
                checks=["Compare executed configuration to selected action"],
            )
        if task == "reusable_methods":
            return response_type(
                kind="reusable_method",
                conditions="Same ranking protocol and action space",
                content={
                    "procedure": "Retain changes that improve the paired validation score",
                    "counterexample": "A failed training job provides no estimate",
                },
            )
        return DemoReasoner(self.ledger).complete(task, payload, response_type)
