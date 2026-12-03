# OpenRSE

OpenRSE 是自动化推荐算法工程师。在固定数据和评测协议下，Agent 分析代码、提出并实现改进，训练和评测候选，再根据结果继续研究。框架包含 Proposal、Execution、Evolution 三个模块、13 个步骤和 28 个可选方法实例，使用 mini-swe-agent 执行源码探索与修改。

本仓库交付可运行框架及六类推荐任务。每个任务独立启动，默认执行基线和两轮研究。

## 框架架构

```mermaid
flowchart TB
    Input["任务 YAML · CLI · 本地工作台"] --> Control["orchestrator.py<br/>基线、研究轮次、冠军与结果"]
    subgraph Research["三模块 · 13 步 · 28 个可选研究实例"]
        direction LR
        P["proposal/<br/>范围、知识、生成、筛选、计划"] --> E["execution/<br/>仓库、实现、训练、评测、分析"]
        E --> V["evolution/<br/>证据、经验、更新"]
    end
    Control --> P
    V -->|研究反馈供下一轮使用| P
    P --> Runtime["runtime/ + prompts/<br/>结构化 LLM、mini-swe、工具、上下文、预算"]
    E --> Runtime
    V --> Runtime
    E --> Tasks["tasks/<br/>TIGER · HSTU · WuKong · RankMixer · IntSR · OneTrans<br/>数据、训练、预测、固定评分"]
    Tasks --> Env["本机 Python / GPU<br/>可选 Docker"]
    Control --> Results["workflow.py + store.py<br/>检查点、运行记录、结果与恢复"]
```

三个模块均采用 `flow.py`、`steps.py`、`interfaces.py`、`methods/`：分别负责步骤编排、实例选择与公共校验、输入输出契约、方法实现。方法按步骤归档，`methods/__init__.py` 注册与导出；六任务适配器负责各自的执行协议。

| 模块 | 方法代码位置 | 计入 28 项的实例数 |
| --- | --- | --- |
| 提议 | [proposal/methods/](src/openrse/proposal/methods/)：范围、知识、生成、筛选、计划 | 13 |
| 执行 | [execution/methods/](src/openrse/execution/methods/)：意图、机制、固定评测、效果、假设、分群 | 6 |
| 自进化 | [evolution/methods/](src/openrse/evolution/methods/)：反馈、经验、更新 | 9 |

基础仓库分析、实现、训练、额外解码计划及 default 别名/组合继续保留，不重复计入 28 项。方法选择与 harness 选择分别配置，研究方法可复用结构化 LLM 或 mini-swe 的执行能力。

## 安装

需要 Python 3.10+、Git、Bash 和任务所需的 GPU 环境。Windows 建议使用短路径，例如 `D:\OpenRSE`。

```sh
git clone https://github.com/openrse/OpenRSE.git
cd OpenRSE
python -m venv .venv
```

激活环境：Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`；Linux Bash 执行 `source .venv/bin/activate`。随后安装框架：

```sh
python -m pip install -e ".[agent]"
```

任务训练需要 CUDA 版 PyTorch。在已具备 CUDA PyTorch 的训练环境中，从仓库根目录安装任务依赖：

```sh
python -m pip install ".[tasks]"
```

框架与训练可以使用不同 Python。任务解释器按 `--task-python <路径>`、`OPENRSE_TASK_PYTHON`、本项目 `.venv-gpu/` 和当前解释器依次选择。首次运行会下载固定版本的上游代码及约 942 MB 的公共数据包；数据和权重保留本地。[来源说明](THIRD_PARTY.md)

## API 配置

默认模型为 `openai/deepseek-v4.1-flash`，已测端点为 `https://vip.auto-code.net/v1`。也可使用支持 OpenAI 兼容 Chat Completions 与原生工具调用的服务，修改任务 YAML 中的 `model.model_name`。

Windows PowerShell：保存一次后，后续运行自动读取。将 Bash 路径替换为本机 Git Bash；Key 隐藏输入并使用当前用户的 DPAPI 加密保存。

```powershell
openrse configure-api --api-base https://vip.auto-code.net/v1 --bash 'C:\Program Files\Git\bin\bash.exe'
# 使用独立训练环境时设置：
$env:OPENRSE_TASK_PYTHON = 'D:\path\to\cuda-env\python.exe'
```

Linux Bash：

```bash
export OPENRSE_API_BASE=https://vip.auto-code.net/v1
read -rsp 'API key: ' OPENRSE_API_KEY && echo
export OPENRSE_API_KEY
# 使用独立训练环境时设置：
export OPENRSE_TASK_PYTHON=/path/to/cuda-env/bin/python
```

连通性检查会发送一次模型请求：

```sh
openrse check-api --config configs/tasks/hstu_beauty.yaml
```

## 运行六类任务

统一入口为 `openrse run <任务名>`。也可以使用 `openrse run --config <YAML>`。

| 任务 | 数据 / 指标 | 配置 | 启动命令 |
| --- | --- | --- | --- |
| TIGER | Amazon Beauty / NDCG@10，固定权重解码 | [tiger_beauty.yaml](configs/tasks/tiger_beauty.yaml) | `openrse run tiger` |
| HSTU | Amazon Beauty / 全库 NDCG@10 | [hstu_beauty.yaml](configs/tasks/hstu_beauty.yaml) | `openrse run hstu` |
| WuKong | MovieLens Latest / AUC | [wukong_movielenslatest.yaml](configs/tasks/wukong_movielenslatest.yaml) | `openrse run wukong` |
| RankMixer | Criteo-5M / AUC | [rankmixer_criteo5m.yaml](configs/tasks/rankmixer_criteo5m.yaml) | `openrse run rankmixer` |
| IntSR | Amazon Kindle / 推荐与搜索 Macro NDCG@10 | [intsr_kindle.yaml](configs/tasks/intsr_kindle.yaml) | `openrse run intsr` |
| OneTrans | KuaiSAR v2 / 固定 204,800 条验证记录的 Click AUC | [onetrans_kuaisar.yaml](configs/tasks/onetrans_kuaisar.yaml) | `openrse run onetrans` |

Linux/WSL 使用本机 CUDA 环境；RankMixer、OneTrans 还需要 NCCL。原生 Windows 上这两项使用支持 GPU 的 Linux Docker 引擎：

```sh
docker build -t openrse-research:cu128 docker/research
openrse run rankmixer --executor docker
openrse run onetrans --executor docker
```

其他任务默认本机执行，也可选择 Docker。`local` 模式下 Agent 命令使用当前用户权限。容器训练使用镜像内的 Python；`--task-python` 指定的宿主机 Python 用于任务准备。

## 配置与工作台

在任务 YAML 中设置 `scenario.goal`、研究方法 `methods`、执行方式 `harnesses`、训练参数与调用预算。框架默认总调用上限为 2000，每轮 1000；TIGER 模板总上限为 1000，实际额度以所选 YAML 为准。费用未知的第三方请求会单独记账。六份 YAML 合计选择全部 28 个实例，选择覆盖不等于各实例取得算法收益。

```sh
openrse run --plan
openrse run hstu --plan
openrse methods --config configs/tasks/hstu_beauty.yaml
openrse ui --port 8517
```

`--plan` 仅预览，不调用 API 或训练。工作台地址为 `http://127.0.0.1:8517`，支持选择任务、实例、harness 与预算，启动并查看实验。新版界面展示三模块流程、步骤详情、指标轨迹、产物及实验对比，并支持中英切换和明暗主题。

工作台随包交付预构建页面，使用 `openrse ui` 不需要 Node.js。若要修改前端，源码位于 `src/openrse/ui/web/`；安装 Node.js 24 后，在仓库根目录执行 `npm ci --prefix src/openrse/ui/web` 和 `npm run build --prefix src/openrse/ui/web`，生成 `src/openrse/ui/index.html`。Python 安装包不包含 Node 依赖或构建缓存。

## HSTU 论文复现

两份独立配置共用这个项目的 HSTU、Amazon Beauty 和全库 NDCG@10。它们也展示了如何给现有 13 个步骤注册方法并通过 YAML 选择。 [方法实现](src/openrse/reproductions/)

| 配置 | 验证的机制 |
| --- | --- |
| [hstu_recrsi.yaml](configs/tasks/hstu_recrsi.yaml) | 每轮短训三种候选和当前父版本，在固定 probe 用户上按 NDCG@10 选择候选。重新从同一初始种子完整训练获选源码，在独立 select 用户上按 0.0001 的最小增益判定晋升。 [RecRSI](https://arxiv.org/abs/2610.39352) |
| [hstu_evorec.yaml](configs/tasks/hstu_evorec.yaml) | 每轮记录假设、源码差异、日志和评测结果。第 5 轮从近期轨迹提炼有证据的技能，并在第 6 轮向研究和代码 Agent 提供适用技能。 [EvoRec](https://arxiv.org/abs/2606.28368) |

```sh
openrse run --config configs/tasks/hstu_recrsi.yaml --plan
openrse run --config configs/tasks/hstu_evorec.yaml --plan
```

配置模型 API 和 HSTU 执行环境后，去掉 `--plan` 即可启动。做小规模本地检查时，可以在配置副本中把 `scenario.device` 设为 `cpu` 并缩小 `scenario.execution.max_optimizer_steps`。RecRSI 还需设置更小的 `scenario.probe_execution.max_optimizer_steps`。EvoRec 至少跑 6 轮才能检查技能生成和后续使用。

RecRSI 用 HSTU 原生的逐 epoch 验证在 probe 用户上选完整训练的权重，并用短训最后一步的权重筛选候选。EvoRec 以本地论文卡提供外部知识，并用词项相似度合并技能。两份配置复现核心流程，使用 Beauty 上的公开验证结果。论文的原数据、模型 API、完整对照实验和线上 A/B 结果需按原实验设置另行验证。

## 结果与恢复

运行结果保存到 `runs/`。`acceptance.json` 汇总正式步骤与 API 调用；`final/summary.json` 和 `final/report.md` 保存结果；`rounds/` 保存每轮计划、源码修改、训练、评测及反馈。

```sh
openrse resume --run-dir runs/<运行目录>
openrse inspect --run-dir runs/<运行目录>
```

恢复沿用已记录预算和检查点，需要相同代码、配置和执行环境。实验完成、指标改善和研究假设成立分别记录；公共验证集分数不是隐藏测试成绩。

## 仓库内容

- `src/openrse/`：框架、工作台和六任务适配器；`tasks/autorse/` 为六任务共享运行代码。
- `configs/tasks/`：六份独立任务配置。
- `sources/papers/intsr/`：IntSR 默认配置使用的三份研究卡。
- `docker/research/`：可选 GPU 执行镜像，支持原生 Windows 上的 NCCL 任务。
- `pyproject.toml`、`.env.example`：安装与环境配置。

运行时生成的根目录 `tasks/`、`vendor/`、`runs/` 和虚拟环境不提交。OpenRSE 自有代码采用 [Apache 2.0](LICENSE)；上游代码、数据与权重各自遵循[第三方条款](THIRD_PARTY.md)。
