# OpenRSE

OpenRSE 是自动化推荐算法工程师。它在固定数据和评测协议下运行基线，提出和实现改进，再训练、评测候选并记录实验依据。[工作流](WORKFLOW.md) · [工程计划](ENGINEERING_PLAN.md)

公开仓库：[Mintwyz/Open-RSE](https://github.com/Mintwyz/Open-RSE)。

```sh
git clone https://github.com/Mintwyz/Open-RSE.git
cd Open-RSE
```

## 运行一个任务

完成一次[安装与配置](#安装与配置)后，从仓库根目录执行：

```sh
openrse run hstu
```

六个内置任务共用 `openrse run <任务名>`。每份 YAML 声明研究目标、方法和验收分工；各任务执行一次基线及两轮研究。默认使用本机 Python/GPU 和 `openai/deepseek-v4.1-flash`。用 `openrse run --plan` 查看分工，`openrse run hstu --plan` 预览 HSTU 的阶段及方法。

## 六项推荐任务

| 任务名 | 数据与指标 | 本任务代码 | 配置模板 |
| --- | --- | --- | --- |
| `tiger` | Amazon Beauty，完整验证集 NDCG@10 | [固定权重解码](src/openrse/tasks/tiger/) | [tiger_beauty.yaml](configs/tasks/tiger_beauty.yaml) |
| `hstu` | Amazon Beauty，全库 NDCG@10 | [序列推荐与结构检查](src/openrse/tasks/hstu/) | [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) |
| `wukong` | MovieLens Latest，AUC | [点击预测与短训筛选](src/openrse/tasks/wukong/) | [wukong_movielenslatest.yaml](configs/tasks/wukong_movielenslatest.yaml) |
| `rankmixer` | Criteo-5M，AUC | [点击预测与跨轮经验](src/openrse/tasks/rankmixer/) | [rankmixer_criteo5m.yaml](configs/tasks/rankmixer_criteo5m.yaml) |
| `intsr` | Amazon Kindle，推荐与搜索的 Macro NDCG@10 | [双场景推荐](src/openrse/tasks/intsr/) | [intsr_kindle.yaml](configs/tasks/intsr_kindle.yaml) |
| `onetrans` | KuaiSAR v2，前 204,800 条验证记录的 Click AUC | [点击预测与策略学习](src/openrse/tasks/onetrans/) | [onetrans_kuaisar.yaml](configs/tasks/onetrans_kuaisar.yaml) |

方法组合见[六项任务的 13 步实例表](WORKFLOW.md#15-六项任务的实例选择)。本轮同源码串行复验的方案、正式分数、耗时和观察状态见[六任务报告](examples/results/refactor_20261127.md)；历史版本、离线回归和独立行为验收见[测试台账](TESTING.md#如何测试)。

## 安装与配置

OpenRSE 需要 Python 3.10+、Git 和 Bash。任务训练可以复用另一套安装了 CUDA PyTorch 的 Python。首次使用六项任务时会下载固定版本的上游源码及约 942 MB 的共享数据包。各任务的训练依赖位于下载后的 `vendor/AutoRSE/benchmark/tasks/<任务名>_task/environment/requirements.txt`。[上游版本与数据来源](THIRD_PARTY.md)

**Windows PowerShell**（从仓库根目录执行）

Windows 建议使用较短的仓库路径，例如 `D:\Open-RSE`；任务准备和测试会创建多层子目录，过深的父目录可能触发系统路径长度限制。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[agent]"
```

已有 CUDA PyTorch 的主机可用下列命令创建项目训练环境（本机验证使用 Python 3.10）。把首行路径替换为已有 CUDA 解释器；`.[tasks]` 一次安装六项任务的依赖。OpenRSE 会自动找到 `.venv-gpu/`。如已有配好依赖的其他环境，也可用环境变量 `OPENRSE_TASK_PYTHON` 指向其解释器。

```powershell
& 'C:\path\to\cuda-env\python.exe' -m venv --system-site-packages .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install ".[tasks]"
```

首次保存 API 配置时，把 Git Bash 路径替换为本机路径。下面的地址对应已验证的 Auto-Code 接口，请使用该服务签发的 Key。`configure-api` 会隐藏输入，并使用当前 Windows 用户的 DPAPI 加密保存。

```powershell
openrse configure-api --api-base https://vip.auto-code.net/v1 --bash 'C:\Program Files\Git\bin\bash.exe'
```

以后在本项目环境执行 `openrse run <任务名>` 即可。若直接使用未激活的 PowerShell，程序路径为 `.\.venv\Scripts\openrse.exe`。可用 `openrse configure-api --status` 查看凭据配置状态。

**Linux / Bash**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[agent]'
export OPENRSE_TASK_PYTHON=/path/to/cuda-env/bin/python
export OPENRSE_API_BASE=https://vip.auto-code.net/v1
read -rsp 'Auto-Code API key: ' OPENRSE_API_KEY && echo
export OPENRSE_API_KEY
```

Linux 也可用 `"$OPENRSE_TASK_PYTHON" -m pip install ".[tasks]"` 补齐六任务依赖。常用主机可以通过 shell 配置和凭据管理器提供这些环境变量。现有进程环境变量优先。本项目的模型接口使用 OpenAI 兼容的 Chat Completions 和原生工具调用。运行会消耗模型调用和 GPU 时间；第三方未返回金额时，账本记录为费用未知。

上述模型和端点是已测配置，不要求所有使用者使用同一家服务。接入其他兼容服务时，设置自己的 `OPENRSE_API_BASE`、`OPENRSE_API_KEY`，并修改任务 YAML 的 `model.model_name`（LiteLLM 的 OpenAI 兼容路由通常使用 `openai/<模型 ID>`）。先用 `openrse check-api --config <YAML>` 验证接口；该命令会发送模型请求。不要将 Key 写入 YAML 或提交到仓库。

若排查确认 API 直连正常、经本机代理失败，可在启动终端的 `NO_PROXY` 中追加 API 域名后重新执行 `check-api`。这只改变该进程的连接路径，不需要重配密钥或关闭整个系统代理；[本轮报告](examples/results/refactor_20261127.md)记录了该恢复过程。

## 选择执行环境

`local` 适合可信的本机工作环境。agent 命令、候选源码以及行为观察器使用当前用户权限运行。用 `--task-python <路径>` 可指定任务解释器。内置六项都保留候选源码编辑能力。

需要隔离时，先启动支持 GPU 的 Linux Docker 引擎，构建一次镜像，再选择 `docker`。**Windows 原生环境运行 RankMixer、OneTrans 时请选择 Docker**，它们的训练协议依赖 Linux/NCCL。其他任务的本机正式验收进展见[测试台账](TESTING.md#如何测试)。

```sh
docker build -t openrse-research:cu128 docker/research
openrse run rankmixer --executor docker
```

也可在 YAML 中设置 `scenario.executor: docker`，CLI 的 `--executor` 优先。容器内按阶段挂载输入与输出，关闭网络；模型 API 由宿主机调用。自定义镜像可通过 `OPENRSE_SANDBOX_IMAGE` 和 `OPENRSE_AGENT_IMAGE` 指定。

### RankMixer 与 OneTrans 的平台入口

两任务各自只维护一份配置；Windows 和 Linux 使用同一个 `openrse run <任务名>` 入口。平台差异由 `--executor` 和任务 Python 环境决定，两任务均在同一次运行中完成两轮研究。

| 任务 | 唯一配置 | Windows + Docker | Linux 本机 / WSL2 Linux |
| --- | --- | --- | --- |
| RankMixer | [rankmixer_criteo5m.yaml](configs/tasks/rankmixer_criteo5m.yaml) | `run rankmixer --executor docker` | `run rankmixer --executor local` |
| OneTrans | [onetrans_kuaisar.yaml](configs/tasks/onetrans_kuaisar.yaml) | `run onetrans --executor docker` | `run onetrans --executor local` |

**Windows + Docker（沿用现有方式）**

在仓库根目录的 PowerShell 中执行。先按上方 Windows 安装步骤配置宿主机 Python、任务准备依赖及 API；Docker 引擎须运行 Linux 容器并支持 NVIDIA GPU。镜像首次构建一次，后续可直接选择一条任务命令启动。

```powershell
docker build -t openrse-research:cu128 docker/research
.\.venv\Scripts\python.exe -m openrse run rankmixer --executor docker
.\.venv\Scripts\python.exe -m openrse run onetrans --executor docker
```

训练使用容器内 CUDA/NCCL。Windows 宿主机不需要安装 NCCL；`--task-python` 指定的宿主机解释器用于任务准备，不会替换容器内的训练 Python。

**Linux 本机（无需 Docker）**

在 Linux 仓库根目录的 Bash 中执行。先完成上方 Linux 安装与 API 配置；`OPENRSE_TASK_PYTHON` 必须指向已安装 CUDA PyTorch、NCCL 和任务依赖的 **Linux 解释器**。以下检查成功后，选择一条任务命令启动。

```bash
"$OPENRSE_TASK_PYTHON" -m pip install '.[tasks]'
"$OPENRSE_TASK_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; assert torch.distributed.is_nccl_available(), "NCCL unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
./.venv/bin/python -m openrse run rankmixer --executor local --task-python "$OPENRSE_TASK_PYTHON"
./.venv/bin/python -m openrse run onetrans --executor local --task-python "$OPENRSE_TASK_PYTHON"
```

也可把 Linux 训练环境放在 `.venv-gpu/bin/python`；未设置 `OPENRSE_TASK_PYTHON`、未传入 `--task-python` 时，入口自动发现它。两种平台路径都保持当前 v4 的单进程 `torchrun`、DDP 和采样协议。Linux 仍可显式选择 `--executor docker` 使用容器隔离。

WSL2 按 Linux 方式运行整个 OpenRSE，使用独立 Linux 环境与工作目录。迁移时携带源码、配置和原始数据，重新生成任务准备目录并开启新运行；Windows 的 `.venv`、`.venv-gpu`、prepared task 路径及 DPAPI 凭据不能直接复用。同一次运行不能在 `local` 和 `docker` 之间切换后继续恢复。

仅查看配置和阶段时，在对应启动命令末尾添加 `--plan`。该预览不启动训练或调用模型，也不代表 CUDA/NCCL 或 Docker 的运行验证已经通过。

## 查看结果

内置任务主目录的 `acceptance.json` 汇总分配实例、取得的步骤回执、正式评测和 API 调用。`phases[].run_dir` 指向各阶段的研究目录，其中的 `final/summary.json` 记录该阶段结果。自定义 YAML 省略 `acceptance` 时，`openrse run --config <YAML>` 运行单项研究，结果见其 `final/summary.json`。[测试台账](TESTING.md)

新研究默认总计最多调用模型 2000 次，每个 13 步研究轮最多 1000 次，每个子 Agent 最多 80 次、1200 秒。配置项为 `budget.max_calls`、`budget.max_calls_per_round`、`agent_step_limit`、`agent_timeout`。筛选默认共用 240 次调用（`probe_max_calls`，两候选各 120），为正式执行保留 200 次（`formal_reserve_calls`）；每种观察的生成和修复累计最多 24 次（`observation_max_calls`），重试不重授额度。`budget.min_agent_calls` 默认 8，`budget.completion_reserve_ratio` 默认 0.2，为尚需执行的检查与反馈留出额度。结构化推理、子 Agent、probe 与修复都计入总账，同一次任务共享总额、费用阈值和截止时间。六份内置配置均只有 main；历史多阶段配置仍共享原预算。显式 YAML 配置和历史运行仍使用各自保存的额度。

源码任务默认 `probe_selection: implementation`：正式执行复用选中 probe 的已测源码和冻结观察，重新训练、重新运行观察程序；`hypothesis` 仍可显式选择。检查器执行错误与科学上的不通过分别记录，检查器局部额度用尽会保留错误证据，继续有效候选的正式评分与反馈。

中断后执行 `openrse resume --run-dir <主目录>`。同一命令恢复单阶段或多阶段实验，沿用存档预算和已记账调用，跳过已完成阶段。默认值增加不会扩大旧运行额度；方法语义变化时必须建立新运行。

新源码运行在训练成功后立即保存训练提交，再完成机制检查。同版本的非终结中断可以核对原计划、源码、命令与产物后继续检查；已完成训练不重复执行。研究检查按阶段生成、逐项判定，共享依赖或检查代码变化会使相关缓存失效。预算耗尽和已收尾运行仍保持原终态；此能力不能跨版本补验历史候选。

已收尾的研究可以从已验证的冠军追加一段独立预算。例如，`openrse continue --from-run runs/study --run-dir runs/study-next --max-rounds 2 --max-calls 80` 会核对原协议、冠军源码、产物和分数，再用该冠军作为新运行的基线。未指定的预算上限沿用父运行设置，调用次数和费用从零开始。多阶段实验可选取含 `state.sqlite` 和 `final` 的阶段目录。新目录中的 `continuation.json` 记录父运行、冠军摘要、原预算和本次预算。

本地工作台（`openrse ui --port 8517`）可在 `http://127.0.0.1:8517` 查看研究或按表单设置启动单个自定义实验。工作台与 CLI 读取同一配置和执行方式。

## 仓库示例与本地任务目录

| 路径 | 用途 |
| --- | --- |
| `examples/toy_recommender/`、`examples/movielens/` | 分别是 demo 的候选仓库和 MovieLens CPU 示例的初始配置。 |
| `examples/results/` | 脱敏实验回执，供读者核对测试台账。启动新实验无需读取。 |
| `sources/papers/intsr/` | IntSR、UnifiedSSR、UniSAR 的中文研究卡和原文定位；IntSR 正式 YAML 默认读取，wheel 同时交付。 |
| `src/openrse/tasks/`、`configs/tasks/` | 随仓库交付的任务适配器与启动模板。 |
| 根目录 `tasks/` | 本地准备的源码、清单和部分权重，Git 忽略。新运行按协议选择目录；恢复或复算旧运行时，查看该运行 `config.resolved.yaml` 中的 `task_manifest` 和 `repository`。 |

发布源码还需保留 `tests/`、`scripts/`、`.github/`、`docker/`、工作流和第三方说明：它们分别支持回归、轨迹审查、CI、Windows 上的 Linux/NCCL 任务及贡献开发。`configs/recipes/` 已退出当前入口，不需要交付。`vendor/`、根目录 `tasks/`、虚拟环境、`runs/`、`build/` 和个人配置由各使用者本地生成，不随源码发布。

HSTU、WuKong、IntSR 当前使用 `source-v2-<摘要>`（协议 v3），RankMixer 和 OneTrans 使用 `source-v3-<摘要>`（协议 v4）。后两者也支持固定到旧 v3 协议。目录编号与协议编号独立，`current-source.json` 记录本地当前绑定。`source-v1/` 属于早期准备结果，历史运行可能直接引用。TIGER 使用独立布局，固定权重任务使用 `tasks/tiger_beauty/`，重训使用其 `retrain-v1/`。[协议与目录映射](src/openrse/tasks/autorse/provenance.py) · [TIGER 准备逻辑](src/openrse/tasks/tiger/prepare.py)

## 代码结构

三个模块 `proposal/`、`execution/`、`evolution/` 共用 `flow.py / interfaces.py / methods.py / steps.py` 主线。执行观察归 `execution/checks.py`，独立 CPU 检查工具归 `check_runner.py`，分群分析归 `segments.py`。长 prompt 分为 `prompts/roles` 与 `prompts/methods`，由公共加载入口读取。知识获取归 `proposal/knowledge.py`，研究策略归 `evolution/policy.py`。`runtime/` 统一提供 LLM、Agent 循环、证据交付和进程管理。任务数据/训练/评分保留在六个独立 adapter 中。[文件职责与合并清单](ENGINEERING_PLAN.md)

## 开发与自定义实验

- **设置研究目标。** 在普通任务 YAML 的 `scenario.goal` 写明要优化的行为，`editable_paths` 可收紧允许改动的源码范围。01 根据目标和源码提出假设、生成搜索空间，02 的 Agent 寻找实现位置。预置参数只是可选线索。`scenario.execution` 与 `scenario.probe_execution` 设置正式/短试验预算，计划可以收紧上限；任务回执核验实际消耗。TIGER 默认复用权重，改结构或训练方法时选择 `training_mode: retrain` 和兼容计划实例。
- **核对研究行为。** 新源码计划的 `ObservationSpec` 声明观察能力、可用输入和对照类型；不成立的计划在交接前拒绝。动态检查按阶段生成并独立执行。研究者还可在 `scenario.behavior_checks` 登记带 SHA-256 的观察脚本。固定分群在评分后执行，诊断缺失不会清除正式分数。[观察契约](src/openrse/execution/interfaces.py) · [正式验收入口](scripts/audit_runs.md)
- **改研究方法。** 三阶段共 13 步。`openrse methods --config configs/tasks/hstu_beauty.yaml` 列出方法、版本和协议兼容性。`methods` 选择实例，`harnesses` 选择执行方式。六份正式 YAML 显式固定 harness。提案、选择、计划和经验提炼使用 `direct_llm`，源码诊断、分析、实现及动态检查使用 `mini_swe`。程序步骤不会无故调用模型。OpenRSE 管理轮次、预算、独立评测、状态与导出。[步骤接口](WORKFLOW.md#14-同一步骤可替换的接口) · [兼容表](TESTING.md#跨任务兼容表)
- **区分判断与执行。** 对意图检查等混合步骤，`direct_llm` 选择检查程序的生成方式；源码编辑仍由实现 Agent 完成。配置回执中的 harness 名称表示路由，是否实际调用以模型账本及子 Agent 轨迹为准。
- **统一验收配置。** 六类任务各自使用 `configs/tasks/` 中的一份 YAML，启动、工作台、测试与验收共享配置。`openrse run --plan` 从配置生成统一实例与 harness 表，六任务均为两轮 main。[验收指南](TESTING.md)
- **自定义单次运行。** `openrse run --config <YAML>` 读取自选模型、方法和预算。`configs/demo.yaml` 和 `configs/movielens.yaml` 分别用于维护者的 toy 和 MovieLens CPU 回归。[测试指南](TESTING.md)
- **接入自己的任务。** 在 Python 包中用 `openrse.task_adapters` 入口组注册适配器工厂，YAML 的 `scenario.adapter` 填注册名称。将模板保存为 `configs/tasks/<名称>.yaml` 即可用 `openrse run <名称>` 启动，其他路径使用 `--config`。[适配器注册示例](CONTRIBUTING.md#task-adapter-plugins)
- **提交前回归。** 离线方法测试与 CI 使用小样本和确定性替身。真实任务和实例验收使用上方的 API 命令，并按台账提交回执。[贡献指南](CONTRIBUTING.md) · [GitHub Actions](https://github.com/Mintwyz/Open-RSE/actions/workflows/ci.yml)

OpenRSE 自有代码采用 [Apache License 2.0](LICENSE)。第三方权重、训练代码与数据各自适用其上游条款。[第三方说明](THIRD_PARTY.md)
