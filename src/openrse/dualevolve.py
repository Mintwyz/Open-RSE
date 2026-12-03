"""DualEvolve's bounded lineage and fixed promotion gate."""

import json
import math
from pathlib import Path

from openrse.contracts import ArtifactBundle, ExperimentResult
from openrse.runtime.workspace import file_digest
from openrse.store import RunStore
from openrse.workflow import write_json


def promotion_gate(gain, seconds, incumbent_seconds, noise_floor, cost_coefficient):
    if not all(math.isfinite(value) for value in (gain, seconds, incumbent_seconds, noise_floor, cost_coefficient)):
        raise ValueError("Promotion requires finite scores and costs.")
    if min(seconds, incumbent_seconds) <= 0 or min(noise_floor, cost_coefficient) < 0:
        raise ValueError("Promotion requires positive training costs and nonnegative calibration.")
    ratio = seconds / incumbent_seconds
    threshold = noise_floor * (1.0 + cost_coefficient * max(0.0, ratio - 1.0))
    return {"gain": gain, "cost_ratio": ratio, "threshold": threshold, "promote": gain > threshold}


def _model(store, experiment):
    raw = store.get(f"result:{experiment}") if experiment else None
    return ExperimentResult.model_validate(raw) if raw else None


def _training_cost(store, result):
    root = result.artifacts.workspace.parent
    if not (root / "training.commit.json").is_file():
        lineage = store.get("continuation") or {}
        origin = lineage.get("measurement_origin")
        if result.kind != "baseline" or not origin:
            raise ValueError("Promotion requires a committed training job.")
        with RunStore(Path(origin["run"]), create=False) as parent:
            measured = _model(parent, origin["experiment"])
            if not measured or measured.code_version != result.code_version or measured.metrics != result.metrics:
                raise ValueError("Inherited promotion cost refers to a different measurement.")
            return _training_cost(parent, measured)
    key = f"training_commit:{result.experiment_id}:{root.relative_to(store.run_dir).as_posix()}"
    committed = store.get(key)
    receipt = root / "training/receipt.json"
    if (not committed or committed["identity"]["candidate"] != result.code_version
            or committed["command_evidence"].get("receipt.json") != file_digest(receipt)):
        raise ValueError("Promotion cost does not match the committed training receipt.")
    record = json.loads(receipt.read_bytes())
    if record["status"] != "success" or record["returncode"] != 0:
        raise ValueError("Promotion training receipt was unsuccessful.")
    return record["elapsed_seconds"]


class DualEvolveLineage:
    def __init__(self, config, store):
        self.config = config.dualevolve
        self.scenario = config.scenario
        self.store = store

    def position(self, number):
        width = len(self.config.beam_widths)
        group, slot = divmod(number - 1, width)
        return group + 1, slot, group * width + 1

    def _score(self, row):
        if (row is None or row.status != "success" or not row.checks_passed
                or row.protocol_id != self.scenario.protocol_id):
            return None
        value = row.metrics.get(self.scenario.metric)
        if value is None:
            return None
        return value if self.scenario.direction == "max" else -value

    def context(self, ctx, number):
        group, slot, start = self.position(number)
        key = f"dualevolve:group:{group}:start"
        if slot == 0:
            saved = self.store.get(key)
            if saved is None:
                original = ctx.champion.experiment_id
                parent = original
                if group % self.config.rotate_start_every == 0:
                    alternatives = []
                    for old in range(1, start):
                        trial = self.store.get(f"dualevolve:lineage:{old}") or {}
                        row = _model(self.store, trial.get("formal"))
                        if row and row.experiment_id != original and self._score(row) is not None:
                            alternatives.append(row.experiment_id)
                    used = [self.store.get(f"dualevolve:group:{g}:start", {}).get("parent") for g in range(1, group)]
                    if alternatives:
                        recency = {item: index for index, item in enumerate(used)}
                        parent = min(alternatives, key=lambda item: (recency.get(item, -1), item))
                self.store.put_once(key, {"incumbent": original, "parent": parent})
                saved = self.store.get(key)
            return ctx.model_copy(update={"champion": _model(self.store, saved["parent"])}), None
        prior = self.store.get(f"dualevolve:lineage:{number - 1}")
        if prior is None:
            raise ValueError("The preceding DualEvolve lineage step is missing.")
        guidance = None
        if prior["backtracked"]:
            guidance = ("The low-budget lineage stalled. Use the retained reference and propose a structurally different "
                        "mechanism from the last failed or non-improving direction.")
        return ctx.model_copy(update={"champion": _model(self.store, prior["next_parent"])}), guidance

    def empty_result(self, ctx):
        terminal = self.store.get(f"round:{ctx.round_id}:terminal") or {}
        result = ExperimentResult(
            experiment_id=f"exp-{ctx.round_id}", round_id=ctx.round_id, kind="formal",
            status="failed", disposition="infeasible", stage="select_proposal",
            protocol_id=ctx.scenario.protocol_id, error=terminal.get("reason", "No viable candidate."),
            artifacts=ArtifactBundle(workspace=ctx.champion.artifacts.workspace),
        )
        self.store.put_once(f"result:{result.experiment_id}", result.model_dump(mode="json"))
        return result

    def record(self, ctx, result, number):
        group, slot, start = self.position(number)
        prior = self.store.get(f"dualevolve:lineage:{number - 1}", {}) if slot else {}
        selection = self.store.get(f"step:{ctx.round_id}:select_proposal", {}).get("output", {})
        low = _model(self.store, selection.get("probe_experiment_id"))
        low_score = self._score(low)
        high = result if result.kind == "formal" and self._score(result) is not None else None
        parent = ctx.champion.experiment_id
        retained = prior.get("retained", parent)
        best_low = prior.get("best_low")
        stagnant = prior.get("stagnant", 0)
        successor = parent
        backtracked = False
        if low_score is not None:
            successor = (high or low).experiment_id
            if best_low is None or low_score > best_low + self.config.refinement_margin:
                retained, best_low, stagnant = successor, low_score, 0
            else:
                stagnant += 1
                if stagnant >= self.config.backtrack_after:
                    successor, stagnant, backtracked = retained, 0, True
        self.store.put_once(f"dualevolve:lineage:{number}", {
            "parent": parent, "low_winner": low.experiment_id if low else None,
            "low_score": low.metrics.get(ctx.scenario.metric) if low_score is not None else None,
            "formal": high.experiment_id if high else None,
            "retained": retained, "best_low": best_low, "stagnant": stagnant,
            "next_parent": successor, "backtracked": backtracked,
        })
        if slot + 1 < len(self.config.beam_widths):
            return None
        return self._finish_group(group, start, number)

    def _finish_group(self, group, start, number):
        incumbent = _model(self.store, self.store.get(f"dualevolve:group:{group}:start")["incumbent"])
        key = f"dualevolve:promotion:{group}"
        summary = self.store.get(key)
        if summary is None:
            trials = [self.store.get(f"dualevolve:lineage:{step}") for step in range(start, number + 1)]
            candidates = [_model(self.store, item["formal"]) for item in trials if item["formal"]]
            winner = max(candidates, key=self._score) if candidates else None
            decision = {"promote": False, "reason": "no_full_budget_measurement"}
            if winner is not None:
                seconds, incumbent_seconds = _training_cost(self.store, winner), _training_cost(self.store, incumbent)
                decision = promotion_gate(self._score(winner) - self._score(incumbent), seconds, incumbent_seconds,
                                          self.config.noise_floor, self.config.cost_coefficient)
                decision.update(training_seconds=seconds, incumbent_training_seconds=incumbent_seconds)
            previous = self.store.get(f"dualevolve:promotion:{group - 1}") or {}
            summary = dict(decision, group=group, start=start, end=number, incumbent=incumbent.experiment_id,
                           winner=winner.experiment_id if winner else None, trials=trials,
                           nonpromoting=0 if decision["promote"] else previous.get("nonpromoting", 0) + 1)
            self.store.put_once(key, summary)
        if summary["promote"]:
            winner = _model(self.store, summary["winner"])
            self.store.update_champion(winner.model_dump(mode="json"), self.scenario.direction,
                                       self.scenario.metric, self.scenario.protocol_id)
        write_json(self.store.run_dir / "dualevolve" / f"round-{group:03d}-promotion.json", summary)
        return summary
