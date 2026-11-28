"""Fixed-checkpoint TIGER decoding trial used by the scripted loop."""

from openrse.runtime.agent_runner import FakeAgentRunner
from openrse.tasks.autorse.scripted import ControlledDecisions


class TigerDecisions(ControlledDecisions):
    def complete(self, task, payload, response_type):
        if task == "generate_proposals":
            self.ledger.check()
            return response_type(
                proposals=[
                    dict(
                        proposal_id="tie-order",
                        change_object="decoding",
                        hypothesis="Reverse collision ordering within a semantic code",
                        expected_impact="Unmeasured",
                        action={"reverse_collision_order": True},
                        verification="Compare fixed public NDCG@10",
                    )
                ]
            )
        return super().complete(task, payload, response_type)


class TigerRunner(FakeAgentRunner):
    def run(self, request):
        if request.role != "implementer" or "reverse_collision_order" not in request.context.get(
            "changes", {}
        ):
            return super().run(request)
        from openrse.contracts import AgentTaskResult
        from openrse.workflow import write_json

        file = request.workspace / "evaluate.py"
        before = file.read_text(encoding="utf-8")
        token = "for item in lookup.get(code, []):"
        if before.count(token) != 1:
            raise ValueError("Unexpected TIGER collision ordering")
        file.write_text(
            before.replace(token, "for item in reversed(lookup.get(code, [])):"), encoding="utf-8"
        )
        data = {"files": ["evaluate.py"], "artifacts": []}
        request.output_dir.mkdir(parents=True, exist_ok=True)
        trajectory = request.output_dir / "trajectory.json"
        write_json(
            trajectory,
            {"backend": "scripted", "task": request.task_id, "changes": request.context["changes"]},
        )
        return AgentTaskResult(
            task_id=request.task_id,
            status="success",
            summary="Changed collision ordering",
            data=data,
            trajectory=trajectory,
        )
