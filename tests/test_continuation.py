"""Linked continuations preserve the verified parent and allocate a fresh ledger."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pytest

from openrse import cli
from openrse.config import load_config
from openrse.continuation import prepare_continuation, inherited_baseline
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore
from openrse.runtime.jobs import LeaseBusy
from openrse.runtime.workspace import file_digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def parent(tmp_path):
    config = load_config(ROOT / "configs/demo.yaml")
    config.budget.max_rounds = 1
    path = tmp_path / "parent"
    ResearchOrchestrator(config,path).run()
    return path


def test_cli_continuation_preserves_parent_and_only_counts_new_formal_rounds(parent,tmp_path):
    before = (parent/"final/summary.json").read_bytes()
    child = tmp_path/"child"
    assert cli.main(["continue","--from-run",str(parent),"--run-dir",str(child),"--max-rounds","1","--max-calls","90"]) == 0
    with RunStore(parent,create=False) as original, RunStore(child,create=False) as derived:
        assert derived.get("result:baseline")["code_version"] == original.get("champion")["code_version"]
        assert derived.get("round:001:context")["champion"]["artifacts"]["workspace"] == str(child/"rounds/000/workspace")
        assert derived.get("step:000:run_training") is None
        assert derived.get("summary")["candidate_experiments"]["recorded"] == 1
        assert derived.get("summary")["continuation"]["parent_champion"] == original.get("champion")["experiment_id"]
        assert derived.get("budget")["deadline"] != original.get("budget")["deadline"]
        assert derived.get("config")["budget"]["max_calls"] == 90
        assert derived.get("budget")["calls"] < 90
    assert cli.main(["resume","--run-dir",str(child)]) == 0
    assert cli.main(["continue","--from-run",str(parent),"--run-dir",str(child),"--max-rounds","1"]) == 1
    assert (parent/"final/summary.json").read_bytes() == before


def test_modified_parent_and_unfinalized_parent_cannot_fork(parent,tmp_path):
    with RunStore(parent) as old:
        winner=old.get("champion")
        old.set("status","running")
        with pytest.raises(ValueError,match="finalized"): prepare_continuation(parent,tmp_path/"bad",{"max_rounds":2})
        old.set("status","completed")
        (parent/"final/predictions.json").write_text("[]")
    with pytest.raises(ValueError,match="hash mismatch"):
        prepare_continuation(parent,tmp_path/"bad",{"max_rounds":2})
    assert not (tmp_path/"bad").exists()


def test_concurrent_creation_and_resume_verify_the_local_measurement(parent,tmp_path):
    child=tmp_path/"child"
    def fork(_):
        try:
            return prepare_continuation(parent,child,{"max_rounds":2})
        except (ValueError,LeaseBusy):
            return None
    with ThreadPoolExecutor(max_workers=2) as workers:
        values=list(workers.map(fork, range(2)))
    assert sum(bool(v) for v in values)==1
    with RunStore(child,create=False) as store:
        assert store.get("budget") is None
        assert store.get("result:exp-001") is None
        (child/"rounds/000/workspace/model.json").write_text("{}")
        with pytest.raises(ValueError,match="files changed"):
            inherited_baseline(store,load_config(child/"config.resolved.yaml"))


def test_relocates_only_published_capability_artifacts(parent, tmp_path):
    policy = parent / "policies" / "exp-001" / "rule.json"
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text('{"deprioritize": []}')
    capability = {"target": "research_tools", "version": "exp-001", "artifacts": {"report": str(policy)}}
    with RunStore(parent) as original:
        original.set("capabilities", {"research_tools": capability})
        original.set("capability_publication:exp-001", {"output": {"updates": [capability]}, "hashes": {str(policy): file_digest(policy)}})
    child = tmp_path / "copy"
    prepare_continuation(parent, child, {"max_rounds": 1})
    with RunStore(child, create=False) as copied:
        release = copied.get("capabilities")["research_tools"]
        local = Path(release["artifacts"]["report"])
        assert local.is_relative_to(child) and file_digest(local) == file_digest(policy)
    policy.write_text("changed")
    with pytest.raises(ValueError, match="published receipt"):
        prepare_continuation(parent, tmp_path / "rejected", {"max_rounds": 1})
