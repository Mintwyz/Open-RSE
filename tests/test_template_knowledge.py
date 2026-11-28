"""A new task root receives bundled knowledge without replacing user inputs."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openrse.config import load_config
from openrse.proposal.knowledge import read_knowledge
from openrse.config import validate_inputs
from openrse.tasks import BUILTIN_TEMPLATES
from openrse.tasks.autorse import prepare


@pytest.fixture(params=["checkout", "wheel"])
def bundle(tmp_path, monkeypatch, request):
    checkout = tmp_path / "checkout"
    prefix = tmp_path / "prefix"
    installed = prefix / "share/openrse"
    base = checkout if request.param == "checkout" else installed
    # HSTU deliberately carries the sample papers: publishing is not an IntSR branch.
    task = "hstu"
    source = base / "configs/tasks" / BUILTIN_TEMPLATES[task]
    paths = ["../../sources/papers/example/first.md", "../../sources/papers/example/second.md"]
    raw = {"prepare_root": "../..", "scenario": {"task_id": "example", "adapter": task,
        "goal": "Use supplied research evidence", "repository": "../../tasks/hstu/source",
        "knowledge_paths": paths}, "methods": {"retrieve_knowledge": "paper_retrieval"}}
    source.parent.mkdir(parents=True)
    source.write_text(yaml.safe_dump(raw), encoding="utf-8")
    papers = [(source.parent / path).resolve() for path in paths]
    for index, paper in enumerate(papers):
        paper.parent.mkdir(parents=True, exist_ok=True)
        paper.write_text(f"Research material {index} with a cited source.", encoding="utf-8")
    original_get_path = prepare.sysconfig.get_path
    monkeypatch.setattr(prepare.sysconfig, "get_path", lambda name, *args, **kwargs:
        str(prefix) if name == "data" else original_get_path(name, *args, **kwargs))
    monkeypatch.setattr(prepare, "__file__", str(checkout / "src/openrse/tasks/autorse/prepare.py"))
    return SimpleNamespace(root=tmp_path / "launch/work", task=task, source=source,
        papers=papers, raw=raw)


def local_papers(bundle):
    return [(bundle.root / "configs/tasks" / path).resolve()
            for path in bundle.raw["scenario"]["knowledge_paths"]]


def test_empty_root_preview_uses_readable_bundle_and_writes_nothing(bundle):
    before = [paper.read_bytes() for paper in bundle.papers]
    config = prepare.load_task_template(bundle.root, bundle.task, preview=True)
    assert config.scenario.knowledge_paths == bundle.papers
    assert config.scenario.repository == bundle.root / "tasks/hstu/source"
    validate_inputs(config, {"retrieve_knowledge.paper_retrieval"})
    assert not bundle.root.exists()
    assert [paper.read_bytes() for paper in bundle.papers] == before


def test_new_root_seeds_knowledge_and_named_yaml_inputs_match(bundle):
    config = prepare.load_task_template(bundle.root, bundle.task)
    target = bundle.root / "configs/tasks" / BUILTIN_TEMPLATES[bundle.task]
    assert config.scenario.knowledge_paths == local_papers(bundle)
    assert [read_knowledge(path) for path in config.scenario.knowledge_paths] == [
        paper.read_bytes() for paper in bundle.papers]
    assert target.read_bytes() == bundle.source.read_bytes()
    assert config.model_dump(mode="json") == load_config(target).model_dump(mode="json")
    assert prepare.load_task_template(bundle.root, bundle.task, preview=True) == config


def test_existing_material_is_preserved_in_preview_and_publication(bundle):
    first, second = local_papers(bundle)
    first.parent.mkdir(parents=True)
    first.write_text("User-maintained research evidence.", encoding="utf-8")
    before = sorted(path.relative_to(bundle.root) for path in bundle.root.rglob("*"))
    preview = prepare.load_task_template(bundle.root, bundle.task, preview=True)
    assert preview.scenario.knowledge_paths == [first, bundle.papers[1]]
    assert sorted(path.relative_to(bundle.root) for path in bundle.root.rglob("*")) == before
    config = prepare.load_task_template(bundle.root, bundle.task)
    assert config.scenario.knowledge_paths == [first, second]
    assert first.read_text(encoding="utf-8") == "User-maintained research evidence."
    assert second.read_bytes() == bundle.papers[1].read_bytes()


@pytest.mark.parametrize("present", [False, True])
def test_existing_yaml_keeps_custom_knowledge_without_bundle_fallback(bundle, present):
    target = bundle.root / "configs/tasks" / BUILTIN_TEMPLATES[bundle.task]
    target.parent.mkdir(parents=True)
    custom = bundle.root / "custom/research.md"
    if present:
        custom.parent.mkdir()
        custom.write_text("Custom user evidence.", encoding="utf-8")
    bundle.raw["scenario"]["knowledge_paths"] = ["../../custom/research.md"]
    target.write_text(yaml.safe_dump(bundle.raw), encoding="utf-8")
    before = target.read_bytes()
    for preview in (True, False):
        config = prepare.load_task_template(bundle.root, bundle.task, preview=preview)
        assert config.scenario.knowledge_paths == [custom]
        if present:
            validate_inputs(config, {"retrieve_knowledge.paper_retrieval"})
        else:
            with pytest.raises(ValueError, match="Missing knowledge source"):
                validate_inputs(config, {"retrieve_knowledge.paper_retrieval"})
    assert target.read_bytes() == before
    assert not (bundle.root / "sources").exists()
    assert custom.exists() == present


@pytest.mark.parametrize("preview", [False, True])
def test_missing_bundle_knowledge_fails_before_publishing_root(bundle, preview):
    bundle.papers[1].unlink()
    with pytest.raises(ValueError, match="Missing bundled knowledge source"):
        prepare.load_task_template(bundle.root, bundle.task, preview=preview)
    assert not bundle.root.exists()


@pytest.mark.parametrize("relative", ["../../../outside.md", "../../.git/research.md"])
def test_template_publication_rejects_escape_and_git_before_any_write(bundle, relative):
    bundle.raw["scenario"]["knowledge_paths"] = [relative]
    bundle.source.write_text(yaml.safe_dump(bundle.raw), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the task root outside .git"):
        prepare.load_task_template(bundle.root, bundle.task)
    assert not bundle.root.exists()
