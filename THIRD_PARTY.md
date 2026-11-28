# Third-party components

OpenRSE installs or downloads the following components; they are not relicensed by OpenRSE.

| Component | Role | Pinned source / declaration |
| --- | --- | --- |
| mini-swe-agent | Bounded coding-agent loop | `SWE-agent/mini-swe-agent`, commit `04d809ceab9df28f9adaed044884180159172930`; optional dependency in `pyproject.toml` |
| AutoRSE | Upstream baseline code for TIGER, HSTU, WuKong, RankMixer, IntSR and OneTrans | Fetched into `vendor/AutoRSE/` at [commit 369a5f0](https://github.com/Ray-Tiann/AutoRSE/tree/369a5f019687043d80853f813693019a6ed40841/benchmark/tasks) |
| AutoRSE public data | The six public training and validation protocols | `Ray0311/AutoRSE`, bundle `recagent-data-public-v2.zip`. The [pinned installer](https://github.com/Ray-Tiann/AutoRSE/blob/369a5f019687043d80853f813693019a6ed40841/tools/install_public_data.py) verifies the archive and extracted files. |
| MovieLens 100K | Separate CPU ranking example | The setup command checks the [GroupLens ML-100K archive](https://files.grouplens.org/datasets/movielens/ml-100k.zip) by SHA-256. |
| NumPy, Pydantic, PyYAML, setuptools, pytest | Metric computation, contracts, configuration, packaging and development | Version ranges declared in `pyproject.toml` |
| jsdom | Optional local workbench DOM check | Development-only installation; not a workbench runtime dependency |

Each task's upstream Python dependencies are listed in `vendor/AutoRSE/benchmark/tasks/<task>_task/environment/requirements.txt`. Training uses a local copy of the pinned baseline. Consult the upstream notices before redistributing these sources, datasets or weights.

OpenRSE's own code uses [Apache License 2.0](LICENSE). This does not relicense the external components above. The source release excludes downloaded upstream repositories, datasets and checkpoints; users prepare them from their original sources.
