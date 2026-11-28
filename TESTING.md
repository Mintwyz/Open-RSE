# OpenRSE 测试指南与实例台账

## 统一配置与入口

六类任务各保留一份正式配置，位于 `configs/tasks/`。任务名启动、YAML 启动、工作台和真实行为验收使用相同的方法、harness、轮次与预算。每个任务只有两轮 main，无独立前置研究。WuKong 每轮在选择器内对同批两个提议分别短试验，再交付一个提议构建正式计划。

默认配置仅 IntSR 选择 `paper_retrieval`。HSTU、WuKong、OneTrans 使用 `task_diagnostics + historical_experience`，去掉没有资料输入的论文 provider；实例仍可按需配置，六任务的实例覆盖并集保持 28 项。历史轨迹按运行时配置解释。

```powershell
.\.venv\Scripts\python.exe -m openrse run --plan
.\.venv\Scripts\python.exe -m openrse run hstu --plan
.\.venv\Scripts\python.exe -m openrse run hstu --executor local
```

其他任务将 `hstu` 替换为 `tiger`、`wukong`、`rankmixer`、`intsr` 或 `onetrans`。原生 Windows 上 RankMixer、OneTrans 使用 `--executor docker`。统一的实例与 harness 显示表见 [WORKFLOW](WORKFLOW.md#15-六项任务的实例选择)。

提案、选择、计划、假设分析及经验提炼使用 `direct_llm`。源码诊断、仓库分析、代码实现、意图和机制检查使用 `mini_swe`。训练、独立评分、固定分群、事实反馈和状态更新由程序执行。分群在正式评分后运行，诊断不可用不否定正式指标。检查是否实际调用模型，以调用账本和轨迹为准。

`python scripts/verify.py` 执行离线回归，可用 `--task hstu` 限定任务。真实研究统一使用 `openrse run <任务名>`。`python scripts/audit_runs.py <六任务运行根目录>` 只审查已有轨迹，不启动研究，见[验收操作](scripts/audit_runs.md)。运行归档中的解析配置记录当时的方法与预算。

## 六项任务

RankMixer、IntSR、OneTrans 的默认 YAML 使用框架验证训练上限，分别为 400、1500、40 次完整更新。OneTrans 每次更新含 8 个累积微批。上限适用于基线及正式候选，固定评分集保持一致，训练预算写入协议身份和执行回执。移除 `scenario.execution.max_optimizer_steps` 可使用原任务训练日程。短预算运行用于验证实例和闭环，结果应与同预算基线比较。

从仓库根目录执行 `openrse run <任务名>` 即按下表分工运行真实推荐实验。`openrse run --plan` 查看全部阶段与实例分配，`openrse run hstu --plan` 预览某项任务。六份配置合计承担 28 项实例的验收。步骤实例与 harness 见[六项任务的 13 步实例表](WORKFLOW.md#15-六项任务的实例选择)。[安装与配置](README.md#安装与配置)

| 任务名 | 主责实例（共 28 项） | 一次命令运行的实验 | 优先核验的行为 |
| --- | --- | --- | --- |
| `tiger` | 6 项：`open`、`task_diagnostics`、`model_estimate`、`fixed_protocol`、`effect_analysis`、`segment_diagnostics` | 固定 Beauty 权重，评测解码候选 | 核对基线与候选的预测差异、完整公共验证集 NDCG@10 及分群样本数 |
| `hstu` | 5 项：`evidence_reasoning`、`model_plan`、`intent_verification`、`mechanism_verification`、`hypothesis_analysis` | 在 Beauty 上重训 HSTU，检查结构改动 | 计划中的源码改动实际参与模型运行，重载后能全库评测；未接线的实现要有负例 |
| `wukong` | 4 项：`explicit_search`、`probe_screening`、`training_plan`、`selection_statistics` | 在 MovieLens Latest 上对同批两个提议短训筛选，再执行一个正式候选 | 核对 probe 独立 ID、等额预算、失败隔离、选中参数与证据传递、正式 AUC 和后续统计消费 |
| `rankmixer` | 5 项：`historical_experience`、`facts_only`、`reflective_summary`、`reusable_methods`、`context_memory` | 在 Criteo-5M 上执行两轮研究，第二轮读取首轮经验 | 用记忆 ID 将第二轮决策追溯到首轮测量及适用条件 |
| `intsr` | 5 项：`constrained`、`paper_retrieval`、`feature_plan`、`result_feedback`、`process_feedback` | 在 Amazon Kindle 上执行受约束的特征改动并评测推荐与搜索 | 核对资料来源、下游引用、固定候选顺序、两项 NDCG@10 和宏平均 |
| `onetrans` | 3 项：`learned_generation`、`research_tools`、`research_model` | 在 KuaiSAR v2 上执行两轮研究，首轮冷启动，第二轮消费首轮拟合的探索性策略 | 核对真实训练观测、策略版本及下轮加载；探索性更新与独立验证状态分开记录，固定 204,800 条记录评测 Click AUC |

在这组已有命名配置中，每项实例有一个主责任务。每个任务均执行一次基线及两轮 main，在同一运行中传递经验和策略。IntSR 正式 YAML 的 `knowledge_paths` 已接入 `sources/papers/intsr/` 三份研究卡：IntSR、UnifiedSSR、UniSAR，包含版本原文链接、方法定位、可测假设和协议条件。默认命令直接使用这些资料，无需另加启动参数；当前 provider 读取本地 md/txt，不解析 PDF。论文机制与有无资料的决策差异仍需实际验收。任务实现和 YAML 见 [README 的六项推荐任务](README.md#六项推荐任务)。

## 跨任务兼容表

六个命名任务合计分配 28 个实例。下表列出同一个实例换到另一项任务时所需的能力。每列都针对 `configs/tasks/` 中的源码模板。✓ 表示协议可选，— 表示该协议会拒绝配置。各步的输入、输出见[步骤接口](WORKFLOW.md#14-同一步骤可替换的接口)。

| 实例 | TIGER 固定权重 | HSTU | WuKong | RankMixer | IntSR | OneTrans |
| --- | --- | --- | --- | --- | --- | --- |
| 下列 19 个通用实例 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `explicit_search`、`learned_generation` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `feature_plan`、`model_plan`、`training_plan` | — | ✓ | ✓ | ✓ | ✓ | ✓ |
| `intent_verification`、`mechanism_verification` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `probe_screening` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `segment_diagnostics` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **模板协议可选数 / 28** | **25** | **28** | **28** | **28** | **28** | **28** |

19 个通用实例按阶段为：

- 提议（7 项）：`open`、`constrained`、`paper_retrieval`、`task_diagnostics`、`historical_experience`、`evidence_reasoning`、`model_estimate`。
- 执行（3 项）：`fixed_protocol`、`effect_analysis`、`hypothesis_analysis`。
- 自进化（9 项）：`result_feedback`、`process_feedback`、`facts_only`、`reflective_summary`、`reusable_methods`、`context_memory`、`selection_statistics`、`research_tools`、`research_model`。

**协议与研究输入。** 可训练源码任务可以选择全部 28 项；TIGER 固定权重协议保留不重训的边界，切换已支持的重训协议后才选择训练类计划。源码显式搜索由当前目标和证据形成候选，不要求任务预设动作。学习型生成可加载同协议的 v2 proposal-feature checkpoint；同时选择 `research_model` 的源码研究也可冷启动，并用本次实测反馈拟合探索性策略供后续轮消费。旧 action-key checkpoint 只保留 legacy 兼容。资料检索需要本地 Markdown 或文本，显式约束需要任务边界，经验和研究模型更新需要真实观测。probe、分群与机制检查还须落实当前计划需要的预算和可观察数据；固定权重场景选择推理阶段的观察，不能因此绕过禁止重训的约束。计入“协议可选”不表示每种假设都可行，也不等于实际行为通过。

**复核。** `openrse methods --config configs/tasks/hstu_beauty.yaml` 列出当前场景的 `task_supported`，不会启动训练或访问模型。修改方法、组合或外部输入后，用 `openrse doctor --config <配置文件>` 做配置预检。`python -m pytest -q tests/test_method_contracts.py tests/test_task_method_matrix.py` 可离线复核 13 个步骤与六任务的 168 个选择边界，并额外核对 TIGER 协议变体。[任务能力规则](src/openrse/tasks/capabilities.py)

## 如何测试

1. **运行。** 执行 `openrse run <任务名>`。Windows 原生环境的 RankMixer、OneTrans 加 `--executor docker`。OpenRSE 会准备数据、执行实验并保存验收报告。任务 YAML 声明方法、分工和阶段，`task_plan` 展开实际运行计划。[验收入口](src/openrse/tasks/acceptance.py)
2. **查回执。** 主目录的 `acceptance.json` 列出 `phases[].run_dir` 和汇总预算。新报告的 `scope: named_workflow_execution` 表示命名运行的执行验收。`observed/assigned` 的分子是有成功步骤及输出回执的实例数（`step_completed`），分母是主责实例数。仅选中（`selected_only`）或未观测（`not_observed`）单列。`provider_responses/provider_attempts` 分别统计已记录返回的模型调用和全部请求。API 验收通过要求各阶段完成预期正式评测、每阶段至少一次实际模型返回，且全部主责实例有正式步骤回执。新源码协议要求组合中的每个计入实例均有各自的输入和输出。`atomic_receipts` 统计具有此类证据的实例数。
3. **验单项。** 按下方 28 行选出本次可验的实例，记录一次可观察输出及其下游消费，再提供负例或配对对照。例如删除某份知识后比较提议，或将未生效的学习率调节作为负例。选中方法、执行所在步骤、达到行为标准、取得指标收益各自登记。
4. **提交证据。** 写明任务、run ID、代码与协议版本、seed、基线和候选指标、成功与失败候选数、各阶段 API 调用及 GPU 耗时。正式协议含 seed=2024。RankMixer 和 OneTrans 还应记录启动器与训练样本顺序；OpenRSE 的单进程与上游单 rank `torchrun` 可能使用不同采样器。

**当前复验。** 架构整理后的六任务按同一源码串行运行，结果、调用、训练耗时和方法行为统一记录在[本轮报告](examples/results/refactor_20261127.md)。版本与后续改进见 [ENGINEERING_PLAN.md](ENGINEERING_PLAN.md)；离线数字见下方发布回归。

**历史证据。** [六任务轨迹与行为审查](examples/results/six_tasks_20261127/README.md)、[HSTU 早期调试](examples/results/hstu_agent_validation_20261124.md)、[执行优化基准](examples/results/execution_optimization_20261125.json)、[TIGER 固定候选回放](examples/results/tiger_observation_replay_20261125.json)各自保留原版本、成功及失败状态。历史运行不作为当前版本重新执行的证明。

**标签访问边界。** 历史 TIGER Agent 读取过正式验证标签；已查轨迹中的参数校准使用训练内部留出集。当前未做操作系统级标签访问隔离，这项修改按用户决定保留待办，成绩登记为验证集观测。

**恢复与贡献。** 中断使用 `openrse resume --run-dir <主目录>`，沿用原账本及可恢复检查点；已收尾运行使用独立续研，详见 [README](README.md#查看结果)。开发者提交应带源码版本、运行编号、原子回执、指标和未通过的观察；本地数据、权重和凭据不提交。[贡献指南](CONTRIBUTING.md)

## Probe 与检查结果验收

以下用例属于通用框架验收，WuKong 使用同一套接口：

| 用例 | 通过标准 |
| --- | --- |
| 纯执行参数改变 | 源码可保持不变；实际启动参数与计划一致，并记录实验身份 |
| 参数未生效 | 当前候选无效，保留计划与执行回执供反馈；不产生有效评分 |
| 两个 probe 中一个失败 | 另一个有效结果仍可被选中；失败记录保留 |
| 研究观察未通过或检查器错误 | 评分有效时继续筛选与正式评测，单独记录观察状态 |
| 两个 probe 全失败 | 保留实际 probe 结果与全部失败引用，执行经验更新并进入下一研究轮；不创建正式计划 |
| 选中结果交付 | 正式计划读取选中 probe 的参数、指标和证据，使用正式预算 |
| 恢复运行 | 已完成 probe 和已有训练产物不重复执行 |
| 筛选与候选子预算 | 两候选各共用 120 次；首候选耗尽仍可测试第二个；跨重试／恢复不重置 |
| 检查生成子预算 | 同实验、同种观察生成和修复累计最多 24 次；已完成证据保留，其余记录 error；取消与全局耗尽继续传播 |
| 程序跨输入复用 | attempt 或选中 probe→formal 复用程序，当前源码／参数／权重重新执行；新权重可让旧 passed 变 failed |
| 复用身份失效 | 冻结判据、程序、shared 或环境变化时重新生成；拒绝含旧绝对路径和内嵌产物哈希的程序 |
| 正式实现交付 | 复用已测源码，仓库分析／实现无新 Agent 调用；正式训练与研究观察重新执行；显式 hypothesis 模式仍可使用 |
| 短训收尾 | 20 步小于 134 步评测周期时调用原生保存并成功 reload／predict；134 步边界不重复保存；无界 268 步训练不变 |
| 执行事实来源 | 配置 0.001、实际 argv 和 optimizer 首个成功 step 为 0.002 时分别记录，父模型实测参数不被 CLI 声明默认覆盖；失败 step 不产生成功观察 |
| 自检与正式输入 | 同一 packet 的日志、模型小型元数据和执行状态在两个入口一致；日志有显式路径和哈希，不从 artifact 目录猜测 |
| 分析建议 | 实施前建议不直接变成 unavailable；结合实施后的源码、实际执行事实和冻结判据重新观察 |
| 动态失败与负对照 | 标准或历史动态执行失败不能静态回退成 passed；显式声明的预期异常／退出码负对照仍可成立 |
| 导入缓存与动作语义 | 标准 bytecode 不触发研究修复，保护源码仍不可改；参数动作核对 execution.parameters，修改说明可独立表达 |
| 规划前的阶段与预算 | 两种 harness 的规划输入都有 probe/formal、真实有效控制和比较目的；默认短训 20 步时，父版本 670 步不成为最低要求；正式预算单独保留 |
| 预算解析一致 | 六任务使用同一纯解析结果做预检和生成执行请求；超出硬上限拒绝；规划不写执行回执，也不要求待创建入口已存在 |
| 不可行结论有据 | 每个 blocker 绑定已提供的硬约束和现存文件；执行控制引用当前值。真实缺失输入、权限及运行条件继续拒绝，短训比较局限作 advisory；正常 ready 不增加审查调用 |
| 选中参数与观察继承 | 正式规划省略时继承实测参数及冻结观察；显式改写观察拒绝；CLI 别名按编码核对，YAML 参数键保留精确语义；错误反馈给出可纠正原因 |
| 方法决策与下游消费 | 两种 harness 共用选择／反思指令；固定候选改变可比证据，选中者进入真实规划步骤；虚构候选拒绝；观察 error／unavailable／failed 分层并写入下一轮记忆 |
| 反思阶段与论文依据 | 仅有 evidence.result 的 probe 反思恢复冻结计划、短训预算和实际测量；三份 IntSR 研究卡以来源及哈希进入提议，不变成预写任务动作 |
| 父实验事实与方法要求 | 诊断接收实测参数和回执哈希；三种生成器、选择器和规划共用方法要求。方法错配或无有效文件引用进入反馈，不拦截有效训练/评分；恢复不新增分析/实施 |
| 冻结目标与父对照 | 同一目标比较候选及父实际值；父无 override 但有实测值可作反例，缺证据为 unavailable，两者都达标不能证明新干预。自检与控制器使用相同输入转换；首步不符不能用峰值替代 |
| 观察整体与经验 | 基础检查通过、正式评分有效和研究观察 error/unavailable 可以同时成立；结果/过程/事实/反思保留各自状态，候选子记录不能覆盖父对照缺证据；新判据只用于后续版本 |

实验执行有效性与研究假设结论分别记录；协议、输入输出和真实参数生效检查可阻断当前候选，辅助研究观察失败不得抹去有效指标。取消、总预算耗尽和共享执行故障结束当前运行。

## 发布回归

以下是源码提交 `4c63e78` 的已完成验收，方法版本为 `+source.10`；结果文档提交为 `c13c2f8`。源文件从整理前 134 个归并为 116 个；旧四格实验脚本、重复真实启动入口和 recipe 包装入口已移除。六任务已完成同源码串行复验，详见 [六任务报告](examples/results/refactor_20261127.md)。后续工作树修改需另列验证，不能沿用这些数字宣称重新通过。

| 检查 | 当前状态 | 证据 |
| --- | --- | --- |
| 结构与诊断交接 | 123 项定向回归通过；另有 21 项配置/接口回归通过 | `build/refactor-20261127/handoff.log`；方法自带额度/提交工具，不再由 runtime 识别诊断实例 |
| 独立任务 worker | 导入路径修复后 16 passed / 2 skipped | 本机 worker、TIGER 命令入口及路径迁移定向复验 |
| 全量 pytest | **929 passed / 9 skipped，461.85 秒** | `build/refactor-20261127/full-final.log` |
| 离线 28 实例与 20 项任务检查 | **28/28、20/20 通过** | `build/verification/all-a85b909d032a/report.json` |
| 干净 wheel | 116 个源文件字节一致，3 份角色 prompt、6 份任务 YAML 一致 | `build/refactor-20261127/final-package-report.json` |
| 六任务真实 API/GPU | **六项均完成两轮；HSTU 经网络恢复续研** | [当前结果](examples/results/refactor_20261127.md)：156 主步骤、202 原子回执及输入哈希、28/28 分配覆盖；观察为 11 passed / 3 failed / 13 error |

2026-11-28 交付补充：工作台嵌套运行目录修复通过 `tests/test_ui.py` 的 **15 项测试**，涵盖列表、详情、产物、比较、取消和路径校验。该修改单独验证，未新增 API/GPU 实验；上表完整回归与六任务分数仍属于原快照。

维护者回归命令（仓库根目录，安装 `.[dev,agent]`）：

```sh
python scripts/verify.py
python -m pytest -q --basetemp build/pytest-release
python -m openrse doctor --config configs/demo.yaml
python -m openrse run --plan
python -m pip wheel . --no-deps --wheel-dir dist
```

`--basetemp` 是 pytest 专用临时目录，每次会清空，不能指向数据或运行目录。原生集成测试按平台/可选依赖如实记录跳过；GitHub Linux/Windows × Python 3.10/3.13 以 PR Checks 为准。离线测试通过与真实算法收益分别记录。

### 历史开发快照

这些记录属于各自修改时点，不能代替当前版本验收。日志都在本机忽略目录中。

| 快照 | pytest 通过／跳过 | 离线实例／任务检查 | 日志位置 |
| --- | --- | --- | --- |
| 11-25，PR #6 | 712／9 | 28/28、20/20 | `build/pr-release-20261125/` |
| 11-26，参数实验及 observer 环境修复 | 730／9（首次启动前 728／9） | 28/28、20/20 | `build/wukong-final-env-20261126.log` |
| 11-26，子预算与检查复用 | 772／9 | 28/28、20/20 | `build/optimized-final-20261126.log` |
| 11-26，执行事实与证据交接 | 799／11，optimizer CPU 补验 2 项 | 28/28、20/20 | `build/optimized-recheck-final-20261126.log` |
| 11-26，阶段与可行性契约 | 861／11 | 28/28、20/20 | `build/phase-contract-final-20261126.log` |
| 11-26，共享方法指令与论文资料 | 899／11 | 28/28、20/20 | `build/shared-method-final-20261126.log` |

### WuKong 真实研究记录

| 运行 | 调用数 | 测量与停止边界 |
| --- | --- | --- |
| [首次短试验](examples/results/wukong_probe_research_20261126.md) | 473 | 基线 670 步、两个 probe 各 20 步；正式执行预留不足，partial，无正式候选评分或经验更新 |
| [首次执行优化](examples/results/wukong_optimized_20261126.md) | 146 | 首轮正式 AUC 0.96250488、记忆版本 1；第二轮提议后主动结束；观察交接缺陷不能记为行为通过 |
| [证据交接复验](examples/results/wukong_recheck_20261126.md) | 203（200 返回、3 provider_error） | 两轮正式评分及反馈完成，记忆版本 2；Champion AUC 0.96304482；两个 probe 失败、首轮机制 error 保留 |
| [11 月 26 日阶段契约与反思](examples/results/wukong_shared_method_20261126.md) | 307（306 返回、1 provider_error） | 该源码快照完成 4 个 probe、2 个正式候选及反馈；记忆版本 2；Champion AUC 0.96250488；观察 2 passed／4 error，第二轮选中计划无独立观察 |

203 次的证据交接复验基线 AUC 0.96198659，两个正式候选均训练 670 步；有效 probe 各 20 步。前两次优化运行合计 349 次调用，沿用同一授权的截止时间和费用上限；未知费用不代表免费。旧复验断网后使用原版本、原账本人工审计恢复，不是网络故障自动恢复。

**11-26 的阶段契约与共享反思版本已在 307 次调用中完成真实闭环。** 其源码 SHA-256 对应当时 PR #7，四个 probe 各 20 步，正式候选分别 670／1072 步；基线 AUC 0.96133717，最终 0.96250488。两轮正式仓库分析／实现没有新 Agent 调用，LR 机制程序在正式阶段零生成调用复用并重测，第二轮提议读取且引用首轮记忆；研究局限保留为 advisory，没有错误阻断实验。该运行没有使用 model_estimate 或 IntSR 论文，也不包含本轮 P0–P4 修复。

研究检查仍消耗 110 次调用，4 项观察因局部额度／最小启动条件记录 error；第二轮选中计划无独立观察，不能计作检查通过。patience 改动延长训练 402 步；不同运行的基线与方案也不同，不能以 AUC 或调用次数直接证明等算力收益或成本目标。首次运行后原 observer 的 CPU 补验及旧失败记录保持原样。

## 28 个工作流实例

下表保留逐实例的验收条件及已有证据。把本次 API 报告、受控实验或 PR 链接加到对应行。同一轮可以给多行提供证据。

现有证据的范围如下。**T** 为本地 TIGER run `7529d6647c51`，两轮均获得正式评测，基线 0.01718261、首轮 0.01914062、第二轮相对首轮零变化。仓库的[较早一次运行摘要](examples/results/tiger_beauty_20261118.json)记录了另一轮次交接失败的案例。**T2** 为 [TIGER 本机两轮回执](examples/results/tiger_source_research_20261124.json)，包含原子步骤、分群和跨轮反馈；正式标签访问缺口见上文。**M** 为 `build/ml-delivery-verified` 的 MovieLens 100K CPU 两轮。**F/A/L/U** 对应 `build/method-acceptance/` 中的 feature、model、learned、update。**G** 为 TIGER 既有预测的离线分群复算，首轮短/长历史各 11,383/10,980 人。**C** 为 [tests](tests/) 下的离线回归。组合运行的执行回执不替代各实例的正负对照。

**H** 为上文的旧 HSTU 两轮源码研究；**c41a** 为执行优化基准中的局部动态验证。它们属于历史实现，当前方法的独立正负例和真实闭环仍按下表验收。

**W** 为 [WuKong 首次执行优化复验](examples/results/wukong_optimized_20261126.md)，完成一轮正式评分与反馈。**W2** 为 [WuKong 两轮复验](examples/results/wukong_recheck_20261126.md)，完成两轮正式评分与反馈；其中的 probe 失败与检查 error 保留。W2 不包含其后补修的阶段契约和共享方法指令。

**W3** 为 [新版 WuKong 真实闭环](examples/results/wukong_shared_method_20261126.md)，覆盖当前阶段契约、参数交付、检查程序复用及共享反思指令；其局部 error 和空观察计划不算行为通过。没有 model_estimate 成对决策或 IntSR 论文消费证据。

**R27/I27/O27** 为 [2026-11-27 六轨迹报告](examples/results/six_tasks_20261127/README.md) 中的三任务短预算记录。R27 为 RankMixer 两轮，I27 为 IntSR 两轮，O27 为 OneTrans 已测基线与其关联续研。任务配置均无独立前置阶段。运行编号、训练上限、分数、跨轮消费及观察错误在各任务报告中逐项登记。

**F28** 为 [职责整理后的同源码串行复验](examples/results/refactor_20261127.md)。下表区分实际动作、独立观察与尚缺的对照；完整运行状态以该报告为准。

| 主任务 | 实例 ID | 需要观察到的效果与对照 | 已有证据 | 主任务状态 |
| --- | --- | --- | --- | --- |
| TIGER | `open` | 能提出不同可执行方向；与显式约束模式比较，越过任务硬边界的动作仍拒绝 | T、T2、C、F28：两轮生成不同排序方向，保持固定权重和 beam=30 | 已执行；待验：独立对照及标签边界 |
| TIGER | `task_diagnostics` | 注入带哈希的实际父候选函数和测量，提议引用具体证据；删除该证据后不得声称已知 | T、T2、F28 提议引用源码及实测诊断，第二轮引用首轮多样性测量 | 已执行；待验：移除证据对照 |
| TIGER | `fixed_protocol` | 原样重评可复算，父子同协议；预测身份或协议不符时拒绝 | T、T2、C、F28：同一权重与 22,363 用户评分，两轮中性参数均复现父版本 | 已验：既有固定权重评分；代理标签隔离待修复 |
| TIGER | `effect_analysis` | 父子有差值和相同预测分别给出正确差值及有效零结果；缺失测量不能变成 0 | T、T2、C；F28 正确记录首轮正收益、第二轮相对冠军负收益 | 已执行；待验：独立行为对照 |
| TIGER | `segment_diagnostics` | 报每组样本数和父子差值，与独立脚本逐项一致；空群和错位预测显式处理 | G、T2、F28：两轮正式评分覆盖短历史 11,383 / 长历史 10,980 人并保存分组哈希 | 已正式接入；待验：独立复算与负例 |
| WuKong | `explicit_search` | 目标与证据形成合法、去重的候选空间，可提出预设外源码方向；固定生成输出时搜索可重放，数量不足或耗尽明确报告 | C、W3；F28 两轮由目标生成四个候选，含批量与学习率方向 | 已执行；独立搜索对照与迁移待验 |
| TIGER | `model_estimate` | 固定候选和预算，改变证据做配对，保留预估排名及依据；对比正式结果，预估不参与指标落账 | C 受控证据反转；F28 明确依据、成本、风险与可推翻结论的证据，但每轮仅一项候选 | 已验真实理由与规划交付；多候选成对决策及迁移待验 |
| WuKong | `probe_screening` | 同批候选短训且同样本评测，有可比较的 GPU 成本；只进正式训练的候选可晋升，复核 probe 与 formal 排名差异 | C、W3；F28 首轮隔离一个未评分 probe，第二轮比较两个有效分数，再独立正式训练 | 已验失败隔离与实测选择；正式观察仍误继承 20 步判据，短预算区分能力待验 |
| WuKong | `training_plan` | 训练配置写到实际入口；计划、有效学习率等训练回执一致；非生效配置给负例 | C、W3；F28 的 20 步 probe 与 1335 步正式训练，batch/LR 均有实际回执 | 已验参数交付；阶段观察归属待修，独立非生效对照待验 |
| WuKong | `selection_statistics` | 从有效收益、零收益、失败分别归因；恢复不重复计数；固定候选重放时，选择器明确消费统计并比较开关后的选择 | M、U、W3、F28：正式反馈后写入统计回执；当前 probe_screening 未直接读取该表 | 已写入；策略实际消费与独立对照待验 |
| HSTU | `evidence_reasoning` | 候选的假设连接到可查数据或源码；同预算移除关键证据后比较合法提议率及变化 | T、H、C；F28 提出评分头逐维缩放与物品偏置，第二轮按首轮证据调整日程 | 当前两轮闭环已执行；证据消融待验 |
| HSTU | `model_plan` | 结构、张量和重训/加载要求落实，保存重载后能正式评分；错误形状及未接入分支给负例 | C；F28 评分头结构、保存重载、46 epoch/patience 控制均实际执行 | 已验当前结构与计划交付；独立错误形状及未接线负例待验 |
| HSTU | `intent_verification` | 误改仍能执行的候选记录为研究意图未证实；执行约束失败需阻断当前候选；正确补丁有引用 diff 和检查回执 | C；F28 两轮动态意图观察通过，包含形状、初始化、干预、梯度及父对照 | 已验当次语义检查；故意错误补丁与跨任务对照待验 |
| HSTU | `mechanism_verification` | 开关对照显示实际前向路径、梯度或参数更新；未触发不能用正指标替代 | C；F28 两轮真实 checkpoint 参数干预及日程观察通过 | 已验当次参数参与；独立未触发负例与迁移待验 |
| HSTU | `hypothesis_analysis` | 通过、反驳、证据不足均可复核；指标上升但机制未测时只报告关联 | C；F28 HSTU 区分负收益与机制参与，IntSR 正收益但机制证据不足时返回 inconclusive | 已有真实正负结果与证据不足案例；独立受控反转待验 |
| RankMixer | `historical_experience` | 下一轮找回兼容的成功和失败证据，撤回记录被过滤；显式跨运行导入继续核对协议 | R27、F28：第二轮读取首轮经验；F28 选择理由引用首轮调度负收益 | 已验同次运行消费；撤回与跨运行对照待验 |
| RankMixer | `facts_only` | 测量事实可保存、读取且不引入 LLM 结论；无指标状态仍可记录 | C、R27、F28：两轮测量、观察状态和来源写入事实记录 | 已执行；独立负例待验 |
| RankMixer | `reflective_summary` | 输出区分测量、解释、建议和适用条件；下一轮引用明确记录，空证据不编造 | C、W3、R27、F28：保留负收益、检查 error 和条件，第二轮据此转向梯度累积 | 已有主任务真实消费；真实模型隔离对照待验 |
| RankMixer | `reusable_methods` | 产出带前提、步骤和反例的做法；另一合适的运行检索并执行，条件不符时跳过 | F、A、U、R27、F28：生成带前提、反例和未验证状态的做法，不改写旧判据 | 已执行；跨运行迁移消费待验 |
| RankMixer | `context_memory` | 写入版本可回查，重放不重复；启用/禁用后可比较是否少做已失败的实验 | C、R27、F28：首轮写入后第二轮检索并引用 | 已验本轮写入与读取；开关消融待验 |
| IntSR | `constrained` | 合法提议可以执行；违反候选、特征或双任务协议边界的提议失败并留证 | C、I27、F28：固定候选、双任务评分及受保护入口保持原协议 | 已执行；真实违规负例待验 |
| IntSR | `paper_retrieval` | 非空资料带论文定位、来源及哈希进入提议；同预算无资料组作对照 | C、I27；F28 三张卡带哈希进入知识，首轮提议与两轮选择明确引用 | 已验检索与决策引用；移除资料的因果对照待验 |
| IntSR | `feature_plan` | 从合法时点的冻结输入派生特征，训练和推理使用同 schema；不可用输入给负例 | I27 仅评分头改造；F28 实际构造查询交互和候选相关历史特征，训练/预测共享路径 | 实际特征构造与训练评分已接通；独立观察部分通过，机制及负例待验 |
| IntSR | `result_feedback` | 保留 macro 与两子任务值、方向及来源，下游可复算并引用其中一项 | C、I27、F28：保留 rec/search/macro，第二轮选择明确引用首轮三项分数 | 已验多指标跨轮反馈；受控反转待验 |
| IntSR | `process_feedback` | 用一次失败和一次成功验证原因及事件引用；后续建议只针对有证据的失败原因 | C、I27、F28：保留观察 error 与成功训练评分；预算包装仍会遮住 NaN 等首因 | 已执行；首因交接待完善，独立归因对照待验 |
| OneTrans | `learned_generation` | 无策略时冷启动，有策略时加载已记录版本生成新提案；用留出输入和等预算显式搜索对照，不跨协议混训 | L、U、O27；F28 第二轮按哈希加载首轮 bootstrap，将固定 alpha 种子变为分段调度新方案 | 已验加载、预测交付和变异；只有一个种子，多候选质量对照及迁移待验 |
| OneTrans | `research_tools` | 新版本只改变允许的诊断或搜索行为；下一轮调用留证；坏版本拒绝激活、可回退 | M、U、O27；F28 首轮非空降优先级规则实际进入第二轮推理上下文 | 已验规则交付；未触发程序重排，选择影响与回退待验 |
| OneTrans | `research_model` | 首轮实测记录拟合探索性策略，下一轮加载；单独提供独立观测时检验晋升，报告训练来源和验证状态 | M、U、O27；F28 用首轮观测拟合并按哈希消费，最终累计两条观测，promoted=false | 已验在线探索性更新；独立质量验证仍未完成 |
