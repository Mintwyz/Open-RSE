# OpenRSE 工程结构与执行计划

更新：2026-11-28。流程见 [WORKFLOW.md](WORKFLOW.md)，运行见 [README.md](README.md)，测试见 [TESTING.md](TESTING.md)。实测结果与运行编号见[六任务报告](examples/results/refactor_20261127.md)。

## 1. 主线与职责

保留 Proposal、Execution、Evolution 三个模块、13 步和 28 个研究实例。框架控制步骤与预算；实例决定研究方法；runtime 提供执行能力；任务适配器提供数据、训练、预测和固定评分。

| 文件 | 职责 |
| --- | --- |
| 各模块 `flow.py` | 串联步骤、保存结果、处理模块内继续与失败 |
| 各模块 `interfaces.py` | 输入/响应类型与数据约束；不读取日志、不执行命令 |
| 各模块 `steps.py` | 选择实例、执行步骤公共输入输出检查 |
| 各模块 `methods.py` | 实例实现及注册，调用现有 harness 或程序 |

只改位置记为归位；删除重复实现才记为去重。独立的复杂方法可以单列；不为凑文件数把不同职责塞进一个文件，不为小函数新建支持层。

## 2. 顶层控制骨架

| 文件 | 保留职责 |
| --- | --- |
| `__init__.py`、`__main__.py` | 包版本与 `python -m openrse` 入口，各 4 行 |
| `cli.py` | 命令参数与入口调度 |
| `config.py` | YAML、路径、运行前配置检查；调用所属实例的数据输入校验 |
| `contracts.py` | 跨模块共享配置和数据类型 |
| `methods.py` | 注册、组合、harness 绑定、通用步骤、目录装配及方法 prompt 加载 |
| `orchestrator.py` | 基线、研究轮次、Champion 和最终导出 |
| `workflow.py` | 单步检查点、恢复、进度与有界传输重试 |
| `store.py` | SQLite、事件、记忆、运行锁及外部记忆读取 |
| `continuation.py` | 从已完成研究的冠军派生独立预算与新运行 |
| `postprocess.py` | 复用已有正式测量，补齐原运行的分析/演化 |

顶层共 11 个文件。catalog 已并入 methods；观察契约归 Execution；外部研究输入的读取归知识实例、策略实现和 store。续研与后处理保持两种明确状态转换，不合成泛化恢复层。

## 3. 研究实例的专属实现

| 位置 | 职责 |
| --- | --- |
| `proposal/knowledge.py` | 论文资料、任务诊断、历史经验；诊断实例提供证据、6 次探索与 2 次提交、每阶段 120 秒上限 |
| `evolution/policy.py` | research_model 的拟合、预测和 checkpoint；research_tools 的规则表示与消费，供 Proposal 复用 |
| `execution/methods.py` | 仓库分析、实现、训练、评分、分析；可行性证据读取及命令失败解释 |
| `execution/checks.py` | intent/mechanism 的检查程序生成、复用和结果处理；固定脚本观察 |
| `execution/check_runner.py` | `python -I` 使用的 stdlib 检查程序，自检与正式检查共享执行语义 |
| `execution/segments.py` | 分群诊断的样本对齐、评分与回执 |

长角色指令位于 `prompts/roles/`；长实例指令位于 `prompts/methods/`，当前包括 model_estimate、reflective_summary。direct/mini-swe 共用方法指令；短要求和动态参数放所属实例。28 个实例不机械对应 28 份 prompt。

## 4. runtime：共享执行能力

| 文件 | 职责 |
| --- | --- |
| `llm.py` | provider 参数、结构化推理、错误分类、记账重试和 API 连通性检查 |
| `credentials.py` | 本机密钥加载与持久化 |
| `budget.py` | 共用总账、子预算、正式执行预留 |
| `agent_runner.py` | mini-swe 工具循环、限额和轨迹；执行调用方提供的探索/提交策略 |
| `submission.py` | 输出提交与校验；按传入 schema 和工具名收取结果 |
| `harnesses.py` | direct/mini-swe 选择与调用；不再实现诊断实例的研究策略或证据文件收集 |
| `context.py` | 通用输入封装与上下文长度控制 |
| `research_context.py` | 唯一研究证据交付实现：阶段、预算、请求参数、实测回执、文件视图及路径映射 |
| `environment.py` | Agent 短命令、Bash、本机/容器环境和超时收尾 |
| `isolation.py` | 本机与可选 Docker 的身份、挂载和执行边界 |
| `jobs.py`、`supervisor.py` | 进程锁、持久训练/评测启动与接管、回执；保留独立监督进程入口 |
| `workspace.py` | 工作区复制、内容哈希和运行版本信息 |

原 tools 目录已归入 runtime。短命令进程与可接管的长训练进程有不同生命周期，保留区别。任务解释器可独立运行 worker，不能强迫训练环境安装整个 OpenRSE。

## 5. 任务、脚本与检查边界

- 六个 `src/openrse/tasks/<任务>/` 保持独立；数据、训练入口、预算兑现、预测和固定评分由适配器维护，不预选研究答案。根目录 `tasks/` 是本地生成的任务资产，不是适配器源码。
- `src/openrse/tasks/autorse/` 保留共享接入支撑。数据视图与标签重建、预算/采样/优化器记录、OS 准备与训练循环注入、checkpoint 加载和评分职责不同；按真实调用保留，不能整目录视作旧残留。独立 worker 的导入和复制路径已有回归。
- `ui/` 保留工作台；CLI、UI 使用同一任务 YAML 和启动服务。
- 真实研究唯一入口为 `openrse run <task>` 或 `--config <YAML>`。旧 recipe 包装已移除，已有解析配置仍可读取。
- `scripts/verify.py` 只执行离线回归；`scripts/audit_runs.py` 只审查已有轨迹。旧 AX/AY/BX/BY 四格分支与重复研究启动入口已删除；历史证据使用原版本审查。
- fake/scripted 保留为有调用的离线测试能力；真实六任务仍使用已验证 API。
- 预算、固定评分、身份/产物对应、密钥处理保留。重复事实收集与多套路径推断统一到共享证据交付；检查程序复用仍重新测量，不能复用旧结论。
- 科学收益不确定、短训不能证明正式收益、非必需诊断缺失进入研究反馈；冻结计划的必需检查保持原约束。

## 6. 当前验收与后续顺序

第一、二批职责整理已实现：源码从 134 个文件归并为 116 个；harnesses 从 480 行收窄为 193 行；旧目录无转发层。源码方法身份为 `+source.10`。重命名涉及的 import、动态加载、独立 worker、版本依赖、测试和文档同步修改。已有运行保持原样。

1. **离线验收（已通过）**：完整 pytest 929 passed / 9 skipped；28 实例/20 项任务检查、CLI/UI 预览、干净 wheel 及安装后目录检查通过。
2. **六任务串行（已完成）**：六项均得到基线及两轮正式评分和反馈，HSTU 经网络恢复续研；原生 Windows 的 RankMixer/OneTrans 使用已验证 Docker。沿用 YAML 方法分配、训练预算和固定协议，未复跑已完成任务。
3. **逐项轨迹验收（已完成）**：156 主步骤按序执行，202 原子回执及输入哈希一致，28/28 分配覆盖；主流程研究观察 11 passed / 3 failed / 13 error，WuKong probe 另列。结果与待修问题见[本轮报告](examples/results/refactor_20261127.md)。
4. **GitHub 交付**：代码、使用文档和脱敏结果通过[公开仓库](https://github.com/Mintwyz/Open-RSE)交付；环境、数据、权重、凭据和完整运行保留本地。推送状态以执行记录和远端提交为准。

实验失败先定位首个失败步骤，保留证据并修复；禁止改旧分数、冻结判据或运行指纹来宣称通过。本轮实际结果只维护在执行记录与测试台账。

## 7. 本轮实测发现的后续最小修正

以下尚未实现，依据见[六任务实测报告](examples/results/refactor_20261127.md)。继续修改已有职责文件，不新增一套检查或恢复框架。

1. **检查程序交付**：在 `execution/interfaces.py`、`checks.py` 与现有提交工具中收敛辅助文件名/内容契约，自检与最终提交使用同一份程序；研究证据视图保留 helper 的 `.py` 扩展名，减少重复加载错误；缺失对照字段用明确缺失状态，避免 NaN 破坏结果序列化。change 对照两侧的 passed 必须表示是否满足同一候选判据，不能改为“分别符合各自角色”。先修复可复现的文件交付错误，再减少重复生成，保留原始失败原因和提交额度。
2. **probe 与正式观察**：在现有选择到规划交接中标明观察适用阶段；正式计划冻结前明确重建正式预算判据，避免继承 probe 的 20 步上限。修正 `checks.py` 把单独字符串 `/` 误判为不可移植路径的问题；复用程序后仍重新测量当前候选。
3. **解释消费最终事实**：使用现有研究上下文交付最终 diff、实际观察和正式回执，防止 TIGER 的解释仍沿用实现前假设或 pending 状态。指标、意图符合程度和机制因果结论分别记录。

## 8. 公开交付范围

公开版采用 [Apache 2.0](LICENSE)，包含框架、六任务模板、必要示例、研究卡、测试与 CI。工作台嵌套运行目录修复另有 15 项离线测试通过。六任务分数来自本文件记载的研究快照，不代表后续修改重新跑过 API/GPU。

下载的数据、权重、第三方源码、虚拟环境、个人配置和原始轨迹由使用者在本地准备，不包含在源码仓库中。发布版本不携带私有开发历史；保留历史源码指纹供已有证据核对。维护时同步更新 WORKFLOW、TESTING 和本文件。
