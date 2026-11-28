"""The named IntSR task supplies real paper notes without upstream checkout access."""
import hashlib
from pathlib import Path

from openrse.methods import build_registry
from openrse.config import load_task_yaml
from openrse.contracts import ResearchContext, ScopeSpec
from openrse.proposal.interfaces import GenerateInput, KnowledgeInput
from openrse.proposal.methods import EvidenceReasoningGenerator, PaperRetrieval

from test_source_research_methods import source_case


ROOT = Path(__file__).resolve().parents[1]


def test_named_intsr_reads_all_three_papers_with_source_hashes(tmp_path):
    config = load_task_yaml(ROOT / "configs/tasks/intsr_kindle.yaml")
    assert len(config.scenario.knowledge_paths) == 3
    assert all(path.is_relative_to(ROOT / "sources/papers/intsr") for path in config.scenario.knowledge_paths)
    # Explicit papers satisfy the knowledge preflight before any task preparation.
    build_registry().selected(config)
    ctx = ResearchContext(run_dir=tmp_path / "run", round_id="001", scenario=config.scenario)
    sources = PaperRetrieval(None)(KnowledgeInput(ctx, ScopeSpec(task_id=config.scenario.task_id))).sources
    for source, paper in zip(sources, config.scenario.knowledge_paths):
        raw = paper.read_bytes()
        assert source.source == str(paper)
        assert source.sha256 == hashlib.sha256(raw).hexdigest()
        assert source.excerpt == raw.decode("utf-8")
        assert "https://arxiv.org/html/" in source.excerpt
        assert "当前任务可检验的假设" in source.excerpt


def test_retrieved_papers_reach_proposal_generation_without_becoming_task_actions(source_case):
    services, ctx, reasoner = source_case
    before = ctx.scenario.model_dump(mode="json")
    config = load_task_yaml(ROOT / "configs/tasks/intsr_kindle.yaml")
    ctx.scenario.knowledge_paths = config.scenario.knowledge_paths
    scope = ScopeSpec(task_id=ctx.scenario.task_id, constraints=["Preserve the fixed protocol"])
    knowledge = PaperRetrieval(None)(KnowledgeInput(ctx, scope))
    EvidenceReasoningGenerator(services)(GenerateInput(ctx, scope, knowledge, 2))
    _, payload = reasoner.calls[-1]
    assert payload["knowledge"]["sources"] == knowledge.model_dump(mode="json")["sources"]
    after = ctx.scenario.model_dump(mode="json")
    assert after["constraints"] == before["constraints"]
    assert after["interventions"] == before["interventions"]
    assert len(payload["knowledge"]["sources"]) == 3
