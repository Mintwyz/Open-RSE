# Contributing to OpenRSE

OpenRSE is an early research harness. Contributions should improve a traceable research loop without claiming unmeasured recommendation gains. Read [WORKFLOW.md](WORKFLOW.md) for the intended research process and [ENGINEERING_PLAN.md](ENGINEERING_PLAN.md) for implementation status and the current development queue.

## Local setup

Install the project on Python 3.10 or newer. Configure a CUDA task interpreter and the verified model API once. [Setup instructions](README.md#安装与配置)

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,agent]'
```

Use `openrse run --plan` to see the six built-in tasks, phases and their 28 assigned methods. Preview the HSTU phases with `openrse run hstu --plan`, then execute `openrse run hstu`. The run records its phases and observed methods in the root `acceptance.json`. New studies use the host task interpreter by default. Select `--executor docker` for isolation and for RankMixer or OneTrans on native Windows. Keep model credentials in the local credential store or process environment.

## Ownership and extension points

| Area | Entry point | Contribution boundary |
| --- | --- | --- |
| Research orchestration | `src/openrse/orchestrator.py` | Rounds, shared budget, champion and final export |
| Proposal | `src/openrse/proposal/` | Scope, knowledge, generation, selection and planning |
| Execution | `src/openrse/execution/` | Repository analysis, implementation, training, evaluation and interpretation |
| Evolution | `src/openrse/evolution/` | Evidence, experience and updates |
| Agent runtime | `src/openrse/runtime/` | Bounded mini tasks, structured calls, credential loading and submission validation |
| Methods | `methods.py`, package `methods.py` files | Independent method IDs, versions, aliases and compositions |
| Task integration | `src/openrse/tasks/` | Fixed task protocol, allowed changes, commands and artifact checks |
| Workbench | `src/openrse/ui/` | Configuration, preflight, real worker launch and read-only result presentation |

Every necessary workflow step has a class; the alternative research methods are independently registered implementations. Use `python -m openrse methods` as the authoritative catalog. A `planned` method must fail when selected, before a research run is created. It must never silently fall back to `default`.

To implement a method, keep its registered ID, implement its typed input/output contract, add meaningful tests and update its status. Change its version whenever behavior or context semantics change. Preserve old runs; use a new run to validate new semantics. Compositions must not execute the same atomic method twice through aliases.

For a built-in task, edit its adapter package and task YAML. The template's `methods` field selects methods; `acceptance.assigned` allocates verification responsibility. All six built-in templates now have only two main rounds; optional `acceptance.prior` remains supported for custom and historical configurations. These assignments do not bind a research method to one task. Methods must operate on shared contracts; adapters enforce data, execution and evaluation protocols without supplying an exhaustive research action list. Keep requested and observed execution budgets in receipts. The shared `src/openrse/tasks/autorse/` package handles downloads, protocol checks and task execution; root `tasks/` contains generated local assets. Generic command lifecycles belong to `runtime/jobs.py`; knowledge providers belong to `proposal/knowledge.py`, and learned research policies belong to `evolution/policy.py`. [Task directories](README.md#六项推荐任务) · [Acceptance matrix](TESTING.md#六项任务)

The six files under `configs/tasks/` are the canonical built-in task configurations. CLI launch, Workbench and behavioral verification use their declared methods, harnesses and phase budgets. Generate the unified table with `openrse run --plan`; a regression verifies its documented copy. Executable intent and mechanism checks freeze their question and criterion in the plan, and checker repair uses the same candidate and criterion.

Use `runtime/research_context.py` for the experiment kind, effective budget and hard constraints. Keep requested settings separate from measured execution facts; a parent's formal training history is not a probe's minimum budget. When changing method instructions, keep direct and mini-swe harness semantics aligned and preserve the recorded prompt identity. Bundled knowledge must work from both a checkout and an installed wheel.

An auxiliary research observation can be `passed`, `failed`, `error` or `unavailable`. Keep execution and scoring validity separate from these findings. Reusing a checker program requires rerunning it on the current inputs; never reuse its old verdict as a new measurement. Child budgets accumulate across repairs and resume, within the original task budget.

For a submission, include the API acceptance report, relevant step outputs, task protocol, seed, evaluated candidate count, baseline and candidate metrics, and run IDs. Cite all phases if the task compares selectors, imports memory or learns from another run. Include positive and negative controls before marking an individual method verified. Run `python scripts/verify.py` and `python -m pytest -q` for local regression coverage. [Acceptance ledger](TESTING.md)

## Task adapter plugins

An installed Python package can register a zero-argument factory that returns a task adapter. Use a unique name and implement the task adapter contract, including workspace checks, training, prediction and independent metric verification. Register the factory in the package’s `pyproject.toml`.

```toml
[project.entry-points."openrse.task_adapters"]
my_model = "my_package.adapter:make_adapter"
```

Install the package in the controller environment. Set `scenario.adapter: my_model` in the study YAML. From a project containing `configs/tasks/my_study.yaml`, run `openrse run my_study --plan` and `openrse run my_study`. For a template elsewhere, use `openrse run --config PATH`. A custom study can use its own metric, protocol, editable workspace and budget. Omit `acceptance` to run one custom study. The six built-in templates each declare two main research rounds.

## Pull requests

Work on a short-lived branch and open a focused PR. Describe the trigger, resulting behavior, affected contracts/method versions and validation. Include a tiny deterministic regression for a demonstrated bug. Do not add tests that only repeat implementation details.

CI covers Windows and Linux, package installation and the offline test suite. Native integration tests may skip when their platform or optional dependency is unavailable; record skips honestly. GPU runs, provider compatibility and visual UI checks require separate evidence. A passing test suite does not establish recommendation quality.

Preserve the distinction between controller completion, valid candidate evaluation and improvement over baseline. Report failed candidates and unknown provider cost. Never rewrite a failed record into a successful one.

## Files and review evidence

Commit source, tests, portable configuration examples, the editable workflow diagram and documentation. Keep datasets, weights, downloaded third-party repositories, credentials, raw trajectories, local interpreter paths and old implementation copies out of commits. Preparation writes task assets and manifests. The six task configurations remain under `configs/tasks/`; resolved configurations are stored with each run.

The public case summaries under `examples/results/` contain measured results, version identities and evidence locations, not raw model transcripts or credentials. Preserve incomplete runs alongside successful runs. Full local artifacts are deliberately excluded; a summary alone is not a reproducibility package. Later offline fixes must not be described as having passed an earlier API experiment.

Record task, method, protocol, controls and evidence in [TESTING.md](TESTING.md) when validating research behavior. Maintain the execution roadmap in `ENGINEERING_PLAN.md`. Do not create another `ENGINEER_PLAN.md` or maintain `docs/FRAMEWORK.md`. Treat WORKFLOW changes as architecture changes requiring explicit discussion in the PR.

## Licensing

OpenRSE's own code is licensed under [Apache License 2.0](LICENSE). Preserve applicable copyright and license notices. Third-party datasets, papers, checkpoints and source remain subject to their upstream terms; the project license does not grant rights to redistribute them. See [THIRD_PARTY.md](THIRD_PARTY.md).
