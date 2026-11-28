# Audit existing research runs

Each task uses one YAML from [`configs/tasks`](../configs/tasks), with a baseline and two main research rounds. Launch tasks only through the normal CLI; run them serially when sharing one GPU.

```console
python -m openrse run --plan
python -m openrse run hstu --run-dir runs/release-v1/hstu
python -m openrse run wukong --run-dir runs/release-v1/wukong
python scripts/audit_runs.py runs/release-v1
```

The task names are `tiger`, `hstu`, `wukong`, `rankmixer`, `intsr`, and `onetrans`. Native Windows RankMixer and OneTrans use `--executor docker`. Resume with `python -m openrse resume --run-dir <directory>` using the saved budget and configuration.

`audit_runs.py` reads existing runs. It does not launch training, call an API, or create substitute experiments. Offline method regression is `python scripts/verify.py`.

## Read the evidence

The audit writes `<folder>/release-report.json`. By default it reads the named run for each profile from the release folder. Use `--named named.json` to specify existing run directories for individual tasks, for example `{"hstu": "D:/research/runs/ab123"}`. The audit compares the saved request and phase schedule with the canonical template, then verifies phase completion, runtime fingerprints, and the formal atomic input/output receipts for the 28 assigned methods. Incomplete evidence returns exit status 1.

The report also tracks independent positive and negative controls and downstream consumption. Use `--reviews reviews.json` to supply these findings. Keys use `task/method/check` where `check` is `positive`, `negative`, or `downstream_consumption`. Each review identifies the implementation digest from the report, the named run directory, and evidence files retained by the reviewer.

```json
{
  "hstu/evidence_reasoning/positive": {
    "code": "<implementation digest from release-report.json>",
    "runs": {"named": "/absolute/path/to/hstu"},
    "reviewer": "<independent reviewer>",
    "passed": true,
    "finding": "<observed behavior>",
    "evidence": [{"path": "/review/evidence.json", "sha256": "<actual file digest>"}]
  }
}
```

A `downstream_consumption` review also supplies a `handoff` object. The `producer` specifies the accepted `phase`, exact atomic `key`, and optional `field` within its output. The `consumer` specifies a phase, atomic key, and dotted field within its input, such as `scope`. The audit verifies the input digest and compares the cited fields. The reviewer establishes the semantic finding.

Historical four-cell release evidence is retained in its original archives. Re-audit those records with their original source version; the current script handles canonical task runs only.

`openrse continue` creates a standalone descendant, without a named-task acceptance request. This script does not treat it as a canonical task run. Review its lineage, inherited source/artifacts/protocol, non-budget configuration, completed rounds, and atomic receipts explicitly; retain the parent failure and both call ledgers in the result report.

For a measured trial interrupted during interpretation or evolution, use `openrse resume --run-dir PATH --postprocess`. It verifies the archived sources, atomic methods, predictions, and scores against the original budget. Recovery reports are under `postprocess/`. After a repaired evolution failure, `openrse resume --run-dir PATH` continues any unstarted rounds.
