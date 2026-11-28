# OneTrans：最新完成轨迹核对

行为结论：第二轮确有模型排序、LLM 变异和实际参数执行，符合在线学习型生成动作；意图检查错误处理了父方案缺 override 的对照。非空研究规则未被后续轮消费，paper_retrieval 两轮为空。详见 [实例行为审查](BEHAVIOR_AUDIT.md#onetrans)。

运行：`runs/onetrans-short-cycle-20261127-continued`。最后事件：2026-11-27T20:05:53+08:00。

任务目标：Improve OneTrans click AUC on the first 204800 KuaiSAR validation samples.

结果：baseline **0.52559852** → 第一轮 **0.56186323** → 第二轮 **0.52373311**；指标 `auc`，冠军 `exp-001`。

控制器 completed；API 107 次请求，106 次返回；执行器 `docker`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `open` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `paper_retrieval` [P] + `task_diagnostics` [M] + `historical_experience` [P] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `learned_generation` [P + D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `model_estimate` [D] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `training_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `default` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `default` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `reflective_summary` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] + `research_model` [P] + `research_tools` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | open；0 条任务约束 | open；0 条任务约束 |
| 2. `retrieve_knowledge` | 10 条来源 / 3 条诊断；记忆：0 | 11 条来源 / 3 条诊断；记忆：memory-exp-001 |
| 3. `generate_proposals` | 1 个候选；source-5855f3e589f595cd | 1 个候选；source-c5ae263dd49ac254 |
| 4. `select_proposal` | source-5855f3e589f595cd；理由已记录 | source-c5ae263dd49ac254；理由已记录 |
| 5. `build_plan` | 冻结 exp-001；0 项观察；执行预算见下文 | 冻结 exp-002；2 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；mini-swe 读取源码、检查执行可行性 | success；mini-swe 读取源码、检查执行可行性 |
| 7. `implement_and_check` | 基础检查 True；改动 model.json；动态意图 {} | 基础检查 True；改动 无源码改动，参数实验；动态意图 {'unavailable': 1} |
| 8. `run_training` | 真实 40 更新；进程 16.20 分钟 | 真实 40 更新；进程 15.89 分钟 |
| 9. `evaluate` | auc=0.56186323 | auc=0.52373311 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=supported | 实测差值 + LLM 假设解释；verdict=unsupported |
| 11. `select_evidence` | exp-001 结果；11 条过程记录 | exp-002 结果；11 条过程记录 |
| 12. `distill_experience` | 1 条 memory；0 条 insight | 1 条 memory；0 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory, research_model, research_tools | 记忆版本 2；context_memory, research_model, research_tools |

### 第 1 轮研究

learned_generation 无已测策略时由 LLM 冷启动，选择 lr=0.002。正式 AUC 上升，实测反馈拟合首个探索性 bootstrap。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "scripts/train_kuaisar.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 40,
  "parameters": {
    "lr": 0.002
  },
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Only one candidate is supplied, and it is directly comparable to the measured parent: its change_object alters nothing but the launcher learning rate (0.001 -> 0.002), keeping the hybrid optimizer, seed 2024, data view, and fixed protocol (.../execution-b467b118...). Relevance: the goal is click AUC on the first 204800 validation rows, and the parent was trained for only 40 optimizer steps (experiment:baseline:validation, training.optimizer_steps=40, initialization fresh), so under-stepping is a plausible and concrete mechanism that a higher dense learning rate addresses; the recorded baseline…

结果分析摘录：Measured validation effect. Formal candidate AUC was 0.5618632272113168 versus observed parent AUC 0.5255985215995339, a delta of +0.036264705611782855 under the fixed protocol. The candidate receipt records lr=0.002, 40 optimizer steps, and observed parameter updates, so the learning-rate change was executed.

### 第 2 轮研究

learned_generation 按 SHA-256 读取首轮 bootstrap，再由 LLM 生成 sparse-lr=0.2、grad-clip-sparse=90 的新案。40 更新正式评分下降，保留第一轮冠军。

父实验：`exp-001`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "scripts/train_kuaisar.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 40,
  "parameters": {
    "grad-clip-sparse": 90,
    "lr": 0.002,
    "sparse-lr": 0.2
  },
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Relevance: this proposal targets the observed champion's sparse Adagrad group, whose first optimizer step shows lr=0.1 while dense RMSProp uses lr=0.002 (experiment:exp-001; champion execution receipt). Under the fixed 40-optimizer-step budget, raising --sparse-lr to 0.2 and setting --grad-clip-sparse to 90 is a concrete attempt to improve sparse-embedding learning; scripts/train_kuaisar.py exposes both as scalar launcher parameters, and task:onetrans-kuaisar_v2:source-facts permits valid launcher values beyond the optional learning-rate hints. Comparability: it preserves the champion protocol…

结果分析摘录：Measured validation effect. Under the fixed protocol, candidate formal AUC was 0.5237331099767978 versus parent 0.5618632272113168, a delta of -0.03813011723451898. The requested overrides were executed: candidate argv includes --sparse-lr 0.2 and --grad-clip-sparse 90, the receipt records Adagrad first-step lr=0.2, RMSprop lr=0.002, 40 optimizer steps and parameter updates observed, and the checkpoint records sparse_lr=0.2, grad_clip_sparse=90 at global_step=40. The hypothesis that raising sparse-lr to 0.2 with sparse clip 90 would improve click AUC is therefore unsupported for this run; the candidate lost AUC. Observed sparse gradient norms…

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 002 formal | `candidate_consumes_sparse_launcher_overrides` | unavailable |
| 002 formal | `candidate_receipt_records_sparse_optimizer_participation` | passed |

- 初次运行 12 次调用后因 action.execution_parameters 与 action.parameters 未统一而停在计划校验；修复后通过 continue 复用基线，新轨迹 107 次请求/106 次返回。两段合计 119 次请求。
- 第二轮 intent 的候选分支 passed，但 parent_control 因父方案没有这两个 override 返回 unavailable，聚合仍为 unavailable。这是检查程序的对照处理问题；训练后机制检查 passed。
- 首轮 bootstrap 哈希 0d86118aa584bdd3698a598f1fd73e8c0a26837abab93943828f1a0def1f71de，第二轮 policy_inference、policy_generation 使用同一哈希。在线策略被消费，promoted=false，无独立质量验收。
- research_tools 首轮空规则 changed=false；第二轮负收益产生 1 条降优先级规则 changed=true。没有第三轮，尚无非空规则的后续消费证据。
- 每次训练 40 完整更新、320 个累积微批，约 14.2–16.2 分钟。一次 HTTP 500 由原请求级重试恢复；本次没有实测触发新步骤级重试。

## 原始证据位置

- `runs/onetrans-short-cycle-20261127-continued/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/onetrans-short-cycle-20261127-continued/final/summary.json`。
- 第 001 轮：`runs/onetrans-short-cycle-20261127-continued/rounds/001/plan.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/001/result.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/001/evolution.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/001/agents/analyze/trajectory.json`。
- 第 002 轮：`runs/onetrans-short-cycle-20261127-continued/rounds/002/plan.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/002/result.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/002/evolution.json`、`runs/onetrans-short-cycle-20261127-continued/rounds/002/agents/analyze/trajectory.json`。
- `runs/onetrans-short-cycle-20261127-continued/continuation.json`，原运行 `runs/onetrans-short-cycle-20261127` 的 12 次请求另计。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`f3e610b939e9f518dbaa7d1ed22d8d7be9c8ae89ac99399c19e9ea5714adbf74`。Git 基准：`166471b195648605dcf20904fc05a6b7d28181d5`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`4b0448b3d739db9433e0a0f35a3ae39eb501b7f0549e6814d9f6812321dd4512`。
