# OpenRSE 流程说明


## 1. 目标与整体流程

OpenRSE 是一个自动化的推荐算法工程师：围绕已有推荐 baseline，提出研究方案、落实并评估实验，再利用反馈改进后续研究所用的方法。

### 1.1 输入

| 输入              | 含义                                 |
| ----------------- | ------------------------------------ |
| 已有推荐 baseline | 本次研究的起点                       |
| 任务与评测协议    | 明确要解决的推荐任务及结果的评测方式 |
| 知识              | 可供研究使用的已有依据               |
| 预算              | 本次研究可使用的资源边界             |

### 1.2 主流程

```mermaid
flowchart TD
    I[输入：baseline、任务与评测协议、知识、预算] --> P[01 提议]
    P -->|实验计划| X[02 执行]
    X -->|实验结果| E[03 自进化]
    E --> O[整体编排：预算、失败、停止与恢复]
    O --> D{继续迭代？}
    D -->|是| N[带回实验信息与研究方法更新]
    N --> P
    D -->|否| F[交付代码、最优模型、实验结果、研究报告]
```

提议决定研究什么、怎样验证；执行落实方案、运行实验并解释结果；自进化改进后续研究所用的方法。整体编排决定是否继续，并在继续时将两类信息带回下一轮。

### 1.3 阶段输出


| 阶段   | 输出                                            | 内容说明                             |
| ------ | ----------------------------------------------- | ------------------------------------ |
| 提议   | `ProposalSpec`、`ExperimentPlan`            | 研究方案与本轮实验计划               |
| 执行   | `ExperimentResult` + 分析、`ArtifactBundle` | 实验结果、结果解释及相关产物         |
| 自进化 | `EvolutionUpdate`                             | 经验、策略、工具或研究模型的更新版本 |

### 1.4 同一步骤可替换的接口

每个步骤接收一个带 `ctx: ResearchContext` 的请求。下表给出方法实际收到的请求和必须交付的结果。别名、可组合的实例以及可选的 LLM harness 共享所在步骤的契约。原子方法的输出先校验，再交给组合器。步骤返回前还检查本步的语义，例如选中的 proposal ID 必须来自本轮候选。

| 阶段 | 步骤 | 输入 | 输出 |
| --- | --- | --- | --- |
| 提议 | `resolve_scope` | `ScopeInput` | `ScopeSpec` |
| | `retrieve_knowledge` | `KnowledgeInput` | `KnowledgeBundle` |
| | `generate_proposals` | `GenerateInput` | `ProposalBatch` |
| | `select_proposal` | `SelectInput` | `Selection` |
| | `build_plan` | `PlanInput` | `PlanDetails` |
| 执行 | `analyze_repository` | `RepositoryInput` | `AgentTaskResult` |
| | `implement_and_check` | `ImplementationInput` | `ImplementationResult` |
| | `run_training` | `TrainingInput` | `TrainingResult` |
| | `evaluate` | `EvaluationInput` | `dict[str, float]`，含任务主指标，值必须有限 |
| | `analyze_result` | `AnalysisInput` | `ResultAnalysis` |
| 自进化 | `select_evidence` | `EvidenceInput` | `EvidenceBundle` |
| | `distill_experience` | `DistillInput` | `DistilledExperience` |
| | `apply_update` | `UpdateInput` | `UpdateReceipt` |

例如，计划方法交付 `PlanDetails`，提议模块再将它与选定的方案、父实验和协议封装为 `ExperimentPlan`。其中 `ExecutionSpec` 传递训练预算、入口与参数，`ObservationSpec` 冻结研究问题和验证判据。任务适配器提供数据、执行与评分协议；预置改动可以作为线索，但不限定研究空间。每种任务可选的实例见[跨任务兼容表](TESTING.md#跨任务兼容表)。

`probe_screening` 在 01 内对同批候选进行独立 ID 的短试验，再将选中提议、实测参数、指标和证据交给正式计划构建器。短试验使用等额预算，正式实验使用正式预算。规划前由共享 `experiment_purpose` 提供阶段、实际预算、比较对象和硬约束，规划与执行共用预算解析；父模型的正式步数不构成 probe 最低步数。单个候选失败不取消其余候选；全部失败时保留实际 probe 记录，进入反馈与下一研究轮，不创建正式计划。实验执行有效性与研究观察结论分别记录，辅助检查错误不抹去有效评分。

### 1.5 六项任务的实例选择

六项任务各自使用一份 `configs/tasks/` YAML。启动、预览、工作台和行为验收读取同一份配置，所有模型方法的 harness 显式固定。下表由 `openrse run --plan` 生成，回归测试核对表格与解析结果。

`D` 表示直接结构化模型调用，`M` 表示具有工具执行能力的 mini-swe，`P` 表示程序执行。训练行同时列出程序执行和按计划触发的检查生成方式。OneTrans 的学习生成包含本地策略评分和模型生成。

<!-- task-matrix:start -->
6 tasks | 28 distinct workflow instances

D = direct_llm, M = mini_swe, P = program. Training checks invoke the configured harness when required.

| main step | tiger | hstu | wukong | rankmixer | intsr | onetrans |
| --- | --- | --- | --- | --- | --- | --- |
| resolve_scope | open [P] | open [P] | open [P] | open [P] | constrained [P] | open [P] |
| retrieve_knowledge | task_diagnostics [M] | task_diagnostics [M] + historical_experience [P] | task_diagnostics [M] + historical_experience [P] | historical_experience [P] + task_diagnostics [M] | paper_retrieval [P] + task_diagnostics [M] | task_diagnostics [M] + historical_experience [P] |
| generate_proposals | evidence_reasoning [D] | evidence_reasoning [D] | explicit_search [D] | explicit_search [D] | explicit_search [D] | learned_generation [P + D] |
| select_proposal | model_estimate [D] | model_estimate [D] | probe_screening [P] | model_estimate [D] | model_estimate [D] | model_estimate [D] |
| build_plan | decoding_plan [D] | model_plan [D] | training_plan [D] | training_plan [D] | feature_plan [D] | training_plan [D] |
| analyze_repository | default [M] | default [M] | default [M] | default [M] | default [M] | default [M] |
| implement_and_check | default [M] | intent_verification [M] | default [M] | default [M] | default [M] | default [M] |
| run_training | default [P + M checks] | mechanism_verification [P + M checks] | default [P + M checks] | default [P + M checks] | default [P + M checks] | default [P + M checks] |
| evaluate | fixed_protocol [P] | fixed_protocol [P] | fixed_protocol [P] | fixed_protocol [P] | fixed_protocol [P] | fixed_protocol [P] |
| analyze_result | effect_analysis [P] + segment_diagnostics [P] + hypothesis_analysis [D] | effect_analysis [P] + hypothesis_analysis [D] | effect_analysis [P] + hypothesis_analysis [D] | effect_analysis [P] + hypothesis_analysis [D] | effect_analysis [P] + hypothesis_analysis [D] | effect_analysis [P] + hypothesis_analysis [D] |
| select_evidence | result_feedback [P] + process_feedback [P] | result_feedback [P] + process_feedback [P] | result_feedback [P] + process_feedback [P] | result_feedback [P] + process_feedback [P] | result_feedback [P] + process_feedback [P] | result_feedback [P] + process_feedback [P] |
| distill_experience | reflective_summary [D] | reflective_summary [D] | reflective_summary [D] | facts_only [P] + reflective_summary [D] + reusable_methods [D] | reflective_summary [D] | reflective_summary [D] |
| apply_update | context_memory [P] | context_memory [P] | context_memory [P] + selection_statistics [P] | context_memory [P] | context_memory [P] | context_memory [P] + research_model [P] + research_tools [P] |

| task | phase | rounds | differences from main |
| --- | --- | --- | --- |
| tiger | main | 2 | same methods |
| hstu | main | 2 | same methods |
| wukong | main | 2 | same methods |
| rankmixer | main | 2 | same methods |
| intsr | main | 2 | same methods |
| onetrans | main | 2 | same methods |
<!-- task-matrix:end -->

### 1.6 实例、Prompt 与执行流程

28 个实例各有注册和实现入口，并非各有一份 prompt 文件。`prompts/roles/` 有 `reasoner.md`、`repo_analyzer.md`、`implementer.md` 三份角色模板；`prompts/methods/` 有 `model_estimate.md`、`reflective_summary.md` 两份共享方法指令，经 顶层 `methods.py` 加载并记录名称和 SHA-256。其他方法要求主要位于所属模块的实例实现中（`methods.py`、`proposal/knowledge.py`）；检查生成要求在 `execution/checks.py`。下表描述正式配置使用的源码研究路径。

| 步骤 | 实例及当前实现方式 |
| --- | --- |
| 确定范围 | `open`、`constrained`：程序生成范围、保留／检查任务约束，无 LLM prompt |
| 获取依据 | `paper_retrieval`：程序读取资料并绑定来源；`historical_experience`：程序检索适用记忆；`task_diagnostics`：实测事实＋专属诊断指令＋LLM |
| 生成提议 | `evidence_reasoning`：专属证据推理指令；`explicit_search`：专属搜索空间指令＋程序去重／排序；`learned_generation`：研究模型排序种子＋专属变异指令；三者源码路径均可调用 LLM |
| 选择提议 | `model_estimate`：共享指令明确目标、可比证据、成本、风险、不确定性和选择理由；`probe_screening`：程序组织短试验并按有效指标选择，下游计划／编码可调用 LLM |
| 制定计划 | `feature_plan`、`model_plan`：共享规划指令，分别附特征 schema、维度／前向／梯度要求；`training_plan`：专属训练规划指令；均使用阶段与执行契约 |
| 分析仓库 | 公共 `default`，不计入 28 项：`repo_analyzer.md`＋当前计划、实际预算、权限及证据约束；选中 probe 复用已验证源码与执行证据，跳过重复仓库分析 |
| 实施与检查 | 公共实施使用 `implementer.md`；`intent_verification` 通过共享检查生成指令和冻结的 intent 问题生成程序，独立执行；选中 probe 可复用已测源码 |
| 训练 | 训练启动为程序；`mechanism_verification` 在训练后用共享检查生成指令和冻结的 mechanism 问题生成程序，独立执行 |
| 固定评测 | `fixed_protocol`：固定评分程序，无 LLM prompt |
| 分析结果 | `effect_analysis`：程序计算差值；`segment_diagnostics`：程序固定分群；`hypothesis_analysis`：专属解释指令＋LLM |
| 选取反馈 | `result_feedback`、`process_feedback`：程序分别提取测量、过程及失败证据，无 LLM prompt |
| 提炼经验 | `facts_only`：程序保存事实；`reflective_summary`：共享指令区分测量事实、原因解释、适用条件和建议，检查器 error／unavailable 不作为算法失败；`reusable_methods`：适用前提、步骤、反例和验证的专属指令＋LLM |
| 更新能力 | `context_memory`、`selection_statistics`、`research_tools`、`research_model`：程序分别更新记忆、统计、研究规则、独立留出比较的提议评分模型；后两项当前不表示任意工具自编程或底层 LLM 微调 |

TIGER 的固定权重路径另有 `decoding_plan`，使用专属解码规划行内指令；不计入上述 28 项研究实例。`default` 别名或组合不表示新增研究方法。

`direct_llm` 与 `mini_swe` 使用相同方法指令，后者增加有界工具探索；方法版本和 prompt 哈希随选择记录保留。反思等仅有结果的输入从当前 run 恢复冻结计划，并传递该结果的阶段、执行回执和测量，不默认成 formal。角色模板、方法指令、阶段契约和输出 schema 共同决定行为。纯程序实例保持程序职责；六任务配置覆盖与实际运行状态分别见 TESTING.md。

## 2. 提议：决定研究什么、怎样验证

必要步骤顺序：

**确定改进空间 → 获取研究依据 → 形成研究方案 → 选择方向／分配实验机会 → 形成本轮实验计划 → 输出。**

### 2.1 确定改进空间

**职责**：明确本轮研究可以探索和改动的范围。

**实现示例**：

- 开放探索：在任务边界内自行选择改进方向。
- 显式约束：限定可探索的方向、组件或动作。

### 2.2 获取研究依据（Knowledge Retriever）

**职责**：获取形成研究方案所需的已有依据。

**实现示例**：

- 推荐论文与方法资料。
- 当前任务与 baseline 的诊断结果。
- 历史推荐实验与经验。

原图的示例同时强调保留依据的来源和适用条件。

### 2.3 形成研究方案（Idea Generator）

**职责**：形成可供后续选择和验证的研究方案。

**实现示例**：

- 证据推理。
- 显式搜索。
- 学习型生成。

这些方式按需要选择或组合，不构成三个连续的必经步骤。

### 2.4 选择方向／分配实验机会（Selection Policy）

**职责**：决定优先探索哪些方向或方案，以及如何分配实验机会。

**实现示例**：

- 经验与模型预估。
- 小规模试验筛选。

选择小规模试验筛选时，选择器在 01 内调用短试验并读取结果，再决定向计划构建器交付哪个提议。短试验发生在正式计划交付之前，使用独立的实验 ID。全部提议被筛除时，记录各项原因并以 `no_viable_proposal` 停止。

### 2.5 形成本轮实验计划（Plan Builder）

**职责**：将选定的研究方案落实为本轮实验计划，明确假设、对照与预算。

**实现示例：推荐改动对象**：

| 计划类型     | 示例内容                       |
| ------------ | ------------------------------ |
| 特征改进计划 | 增加、选择或组合用户与物品特征 |
| 模型改进计划 | 修改表示、交互或序列建模组件   |
| 训练改进计划 | 调整采样、训练目标或超参数     |

这些是可选、可扩展的计划类型，不要求每轮同时覆盖，也不表示按特征、模型、训练依次执行。

每轮 01 交付一份正式 `ExperimentPlan`，其中包含选定的 `ProposalSpec`。交付时一起保存计划和实验 ID，供 02 执行及恢复使用。

计划还要交付可执行预算和所需观察。短试验使用同一计划构建接口及独立执行记录；正式与 probe 的预算不能只写在自然语言里。框架解析预算，任务执行器落实并回传实际更新次数、样本范围和参数。改变正式训练协议的配置使用独立协议摘要。

## 3. 执行：落实方案、运行实验、解释结果

必要步骤顺序：

**理解代码与改动位置 → 实现改动并检查 → 运行训练或小规模试验 → 按固定任务协议评测 → 解释本次实验结果 → 输出。**

### 3.1 理解代码与改动位置（Repository Analyzer）

**职责**：理解现有推荐代码，以及实验计划所涉及的改动位置。

agent 自行选择要读的源码与检查入口，并提交可行性判断。若任务数据、写权限或评测协议与方案的必要前提冲突，02 核对证据并将原方案结算为 `infeasible`。本轮随后进入 03。若查出框架或协议故障，则记录 `framework_error` 并停止源码研究。

新提交须显式列出 `blockers` 和 `required_plan_changes`。`ready` 只表示原计划无需先决修改即可执行；任一列表非空时不能返回 `ready`。冻结观察相互矛盾、或必须修改计划控制参数才可启动时，应报告阻碍并进入后续反馈。所需修改传入下一研究轮，不由执行器悄悄改写本轮计划。

### 3.2 实现改动并检查（Code Executor）

**职责**：落实实验计划中的代码改动，并进行检查。

**实现示例**：从实现核对研究意图，检查代码是否实现了原方案。

Agent 根据计划中已冻结的问题与判据生成可执行检查；代码差异或编译通过本身不算意图成立。适合对照的检查同时运行于父版本。检查脚本执行故障只在同一候选上限次修复；研究观察分别记录通过、未通过、检查错误或证据不足，不通过改判据获得成功。执行约束不满足时修复或淘汰当前候选；辅助观察问题随有效评分进入反馈。

新源码计划中的每项观察声明 capability、inputs 和 comparison。公共能力表提供执行阶段及可用输入，计划生成响应与交接步骤共同校验。change 填写父版本和候选的预期行为，检查程序使用父版本负对照。invariance 检查应保持的行为，measurement 记录正式测量。旧归档观察按原格式读取。

TIGER 的 parent_ranking 和 ranking_change 由原生预检在正式评估作业内执行。前者按 parent_ranking_control 复现中性配置排名，后者按该控制中的 min_changed_users 检验正常模式排名变化。CPU 检查器只执行 cpu_intent 和 cpu_mechanism。可信评估检查预检回执后交付分数。

候选实现、训练或评测出现可修复错误时，02 把诊断和日志交给 agent，在同一计划和剩余预算内创建新的执行尝试。后续尝试记录各自的源码与检查结果。尝试用尽或重复遇到相同错误且源码未变时，结算失败并保留证据。

### 3.3 运行训练或小规模试验（Training Runner）

**职责**：根据当前计划运行训练或小规模试验。

`ExecutionSpec.parameters` 是实际启动输入，不能混入说明文字或协议保留参数。任务适配器向规划与执行提供同源的编码和校验规则；类型及保留字段在计划提交时校验，新 CLI 参数允许先规划、再由 Agent 实现，训练前按实际入口核对。模型本身是否消费了该参数、是否实现预期行为，仍须由后续机制观察验证。

**实现示例**：从运行行为核对机制是否生效，检查新方法是否真正参与训练或预测。

机制检查使用实际源码、训练回执、模型产物或小规模干预。生成的程序与原始输出均归档；证据标记为 Agent 设计的可执行观察。运行步骤即使选 `default`，也须执行计划明确声明的机制观察并留下状态；辅助观察未通过或检查器错误不会自动阻断有效评分。

### 3.4 按固定任务协议评测（Evaluator）

**职责**：按照固定的任务协议评测实验结果。

**原图中的实现说明**：

- 正式实验与短试验分开记录。
- 任务数据、指标与候选集合遵循协议。

### 3.5 解释本次实验结果（Result Analyzer）

**职责**：分析并解释本次实验结果，为后续迭代与研究方法更新提供反馈。

**实现示例**：

| 反馈方式     | 分析内容示例                         |
| ------------ | ------------------------------------ |
| 效果反馈     | 在相同协议下，推荐指标是否提升       |
| 诊断反馈     | 活跃／稀疏用户、热门／长尾物品的表现 |
| 假设关联反馈 | 原本希望改善的问题是否真的改善       |

具体诊断根据任务数据选择，图中示例不要求所有任务采用相同的分群分析。

分群由任务固定程序执行，只读取去标签公开特征，分组规则不依赖本轮假设或候选预测。TIGER/HSTU 使用训练历史长度中位数划分短／长历史；Wukong/OneTrans 使用固定验证集中的用户请求频次；RankMixer 使用数值特征缺失量；IntSR 在推荐／搜索场景内按可见历史长度划分，再合并同类组。原任务评分器在同一批组成员上计算父子指标。分群不调用 LLM；当前正式配置仅 TIGER 启用分群。

`build_plan` 提出算法改进和可执行的意图／机制检查；执行前审查只判断实现、训练、固定协议评分的必要条件。分群和假设解释属于评分后的 Result Analyzer，不生成执行前硬性分群判据。缺失诊断证据明确记录不可用，不否定已完成的正式评分；真实执行错误和评分协议冲突仍会阻止实验。

执行阶段输出 `ExperimentResult` 及分析和 `ArtifactBundle`，将实验结果交给自进化阶段。本轮结果、诊断与当前候选也用于后续推荐方案迭代。

## 4. 自进化：改进后续研究所用的方法

必要步骤的主路径：

**选择更新依据 → 整理研究经验 → 更新研究能力 → 输出。**

### 4.1 选择更新依据

**职责**：选择用于改进研究方法的反馈依据。

**实现示例**：

- 推荐结果反馈：改进是否有效等信息。
- 研究过程反馈：研究中出现的错误、低效等信息。

当前实现从既有回执提取 `check_summary`：基础检查、研究观察整体状态、候选与父对照状态分别保留。候选子检查通过不能覆盖整体 `error/unavailable`。`method_alignment` 记录仓库分析对所选方法的评估，不等同于行为验收；错配和未验证进入反馈，不新增停机步骤。

### 4.2 整理研究经验（Experience Distiller）

**职责**：将选取的研究反馈整理为后续可使用的经验。

**实现示例**：

- 保留事实与状态。
- 形成反思摘要。
- 提炼可复用方法。

原图的示例同时强调保留证据及适用条件。上述形式可以按需要选择，不是三个额外的必经步骤。

### 4.3 更新研究能力（Research Updater）

**职责**：利用反馈或整理后的经验，更新后续研究所用的方法。

**实现示例**：

| 更新对象     | 示例用途             |
| ------------ | -------------------- |
| 上下文与经验 | 供下一轮读取         |
| 选择策略     | 更新统计，供提议使用 |
| 规范与工具   | 调整研究做法         |
| 研究模型参数 | 训练生成或评价模型   |

自进化不要求同时采用全部更新方式，也不必然涉及研究模型参数训练。

### 4.4 可选的直接更新路径

第一张图另用虚线连接「选择更新依据」与「更新研究能力」，对应“统计更新可直接使用反馈”的说明。

当采用这类更新方法时，可以直接使用反馈更新相应状态，不要求为该次统计更新先生成反思摘要或可复用方法。这是主路径之外的可选实现路径，不替代整体流程中的经验整理职责。

自进化阶段输出 `EvolutionUpdate`，将经验、策略、工具或研究模型的更新交给后续编排使用。

## 5. 整体编排与迭代反馈

### 5.1 编排职责

整体编排负责预算、失败、停止与恢复，并判断是否继续迭代。本轮正式执行始终向前结算。只有 03 完成且编排器开启下一研究轮时，才再次进入 01。恢复已交付的计划时，02 读取对应的计划和回执。

- 继续：带回两类信息，形成下一轮推荐方案，并采用更新后的研究方法。
- 结束：交付代码、最优模型、实验结果和研究报告。

### 5.2 两类反馈信息

| 信息类型     | 来源与内容                                     | 下一轮的用途                                         |
| ------------ | ---------------------------------------------- | ---------------------------------------------------- |
| 推荐方案迭代 | 执行阶段的本轮结果、诊断与当前候选             | 为下一轮改进推荐方案提供依据，例如改特征、模型或训练 |
| 研究方法更新 | 自进化阶段更新的经验、选择策略、工具或研究模型 | 改善后续提议与执行所用的方法                         |

这两类信息说明迭代时带回什么，不增加两个独立的必经执行阶段。下一轮研究方案及实验计划仍由提议阶段形成。

## 6. 共享支撑层

共享支撑层服务于整个 workflow，不是三个核心阶段之后追加的串行步骤。

| 共享支撑                      | 第一张图中的职责或内容           |
| ----------------------------- | -------------------------------- |
| Harness Runtime               | Agent Loop、上下文、重试、总预算 |
| Research Tools / Task Adapter | 仓库、数据、训练、评测与产物     |
| Shared Contracts              | 任务、计划、结果、更新记录       |
| Research Store                | 实验轨迹、经验、ChampionRegistry |

本文保留这些支撑能力的名称与范围，不进一步规定工具框架、存储方式或最佳候选的维护规则。
