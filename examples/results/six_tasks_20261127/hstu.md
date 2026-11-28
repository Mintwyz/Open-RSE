# HSTU：最新完成轨迹核对

行为结论：深度改动和意图检查有实测对应；首轮机制检查未完成。第二轮诊断否认已有的 3-block 测量，并将可选提示当限定空间。paper_retrieval 两轮均为空。详见 [实例行为审查](BEHAVIOR_AUDIT.md#hstu)。

运行：`runs/hstu-shared-method-20261126`。最后事件：2026-11-26T21:10:30+08:00。

任务目标：Improve full-catalog Beauty NDCG@10 with the HSTU model under the same validation protocol.

结果：baseline **0.06550961** → 第一轮 **0.06577806** → 第二轮 **0.06363277**；指标 `ndcg_at_10`，冠军 `exp-001`。

控制器 completed；API 152 次请求，152 次返回；执行器 `local`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `open` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `paper_retrieval` [P] + `task_diagnostics` [M] + `historical_experience` [P] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `evidence_reasoning` [D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `model_estimate` [D] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `model_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `intent_verification` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `mechanism_verification` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `reflective_summary` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | open；0 条任务约束 | open；0 条任务约束 |
| 2. `retrieve_knowledge` | 8 条来源 / 3 条诊断；记忆：0 | 9 条来源 / 3 条诊断；记忆：memory-exp-001 |
| 3. `generate_proposals` | 1 个候选；001-blocks3 | 1 个候选；exp-002-num-blocks-2 |
| 4. `select_proposal` | 001-blocks3；理由已记录 | exp-002-num-blocks-2；理由已记录 |
| 5. `build_plan` | 冻结 exp-001；2 项观察；执行预算见下文 | 冻结 exp-002；2 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；mini-swe 读取源码、检查执行可行性 | success；mini-swe 读取源码、检查执行可行性 |
| 7. `implement_and_check` | 基础检查 True；改动 model.json；动态意图 {'passed': 1} | 基础检查 True；改动 model.json；动态意图 {'passed': 1} |
| 8. `run_training` | 真实 8217 更新；进程 9.30 分钟 | 真实 6293 更新；进程 5.17 分钟 |
| 9. `evaluate` | ndcg_at_10=0.06577806 | ndcg_at_10=0.06363277 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=supported | 实测差值 + LLM 假设解释；verdict=unsupported |
| 11. `select_evidence` | exp-001 结果；11 条过程记录 | exp-002 结果；11 条过程记录 |
| 12. `distill_experience` | 1 条 memory；0 条 insight | 1 条 memory；0 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory | 记忆版本 2；context_memory |

### 第 1 轮研究

LLM 从诊断中读到 num_blocks=4 及允许的配置线索，提出 3 blocks；Agent 只改 model.json，真实训练记录 3 blocks。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Relevance: this is the only supplied proposal, and it directly targets the stated goal by reducing HSTU depth from the champion's observed num_blocks=4 to 3 while preserving seed and protocol. The supplied sources support that train.py constructs HSTUModel with --blocks and that the trusted launcher reads num_blocks from model.json and records the observed value, so the intervention is concrete and executable. Comparability: the champion baseline is 0.06550961065751026 NDCG@10 on the fixed protocol, with observed num_blocks=4 and 8042 optimizer steps across 46 epochs; those historical steps ar…

结果分析摘录：Measured validation effect. Formal NDCG@10 increased slightly from parent 0.06550961065751026 to candidate 0.06577805837225091 (delta +0.00026844771474064666). Candidate training argv/receipt record num_blocks=3, matching the intended intervention. The mechanism check for trained_candidate_uses_three_blocks errored because the research checker call budget was exhausted, so independent CPU checkpoint confirmation of three blocks remains unverified; this does not invalidate the valid formal metric. The gain is very small, and no subgroup evidence is available.

### 第 2 轮研究

LLM 引用 memory-exp-001 和第一轮微弱增益，提出 2 blocks；真实训练与 checkpoint 检查确认 2 blocks，正式分数下降。

父实验：`exp-001`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Select exp-002-num-blocks-2. It directly tests the remaining sanctioned depth setting, num_blocks=2 (task:hstu-beauty:source-facts lists [4,3,2]), against the measured 3-block champion under the same fixed protocol, seed, full original validation users, and full-catalog ranking. exp-001:validation observed champion NDCG@10=0.06577805837225091 versus parent 0.06550961065751026, delta +0.00026844771474064666; that gain is very small, so the proposal is correctly framed as weak/exploratory rather than a promised improvement. The change is limited to model.json and uses the existing trusted launch…

结果分析摘录：Measured validation effect. Formal validation NDCG@10 for the 2-block candidate was 0.06363277135069775, lower than the 3-block parent's 0.06577805837225091 (delta -0.0021452870215531578). The intervention was executed and independently confirmed: candidate argv and training receipt record --blocks 2 and observed num_blocks=2; the CPU mechanism check passed with checkpoint model_config.num_blocks=2, exactly two block parameter groups, finite gradients, measurable block participation, and preserved round trip. No subgroup evidence was supplied. The depth-reduction hypothesis is unsupported because the formal metric decreased rather than improv…

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 001 formal | `candidate_config_requests_three_blocks` | passed |
| 001 formal | `trained_candidate_uses_three_blocks` | error |
| 002 formal | `candidate_requests_two_blocks` | passed |
| 002 formal | `trained_candidate_uses_two_blocks` | passed |

- 第一轮机制检查 trained_candidate_uses_three_blocks 因检查额度耗尽为 error；第二轮两项检查通过，且核验父 checkpoint 3 blocks、候选 2 blocks。后续证据不能改写第一轮原检查状态。
- 每轮 evidence_reasoning 生成 1 案，model_estimate 执行单案可行性/成本风险判断。提出 3/2 blocks 的是 LLM，但输入含允许值 [4,3,2]；本轨迹只验证已有配置改动，没有验证陌生架构的自主改造。
- 第二轮提议显式引用 memory-exp-001；反思保留第一轮机制未验证的事实，未将检查额度错误解释为算法失败。

## 原始证据位置

- `runs/hstu-shared-method-20261126/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/hstu-shared-method-20261126/final/summary.json`。
- 第 001 轮：`runs/hstu-shared-method-20261126/rounds/001/plan.json`、`runs/hstu-shared-method-20261126/rounds/001/result.json`、`runs/hstu-shared-method-20261126/rounds/001/evolution.json`、`runs/hstu-shared-method-20261126/rounds/001/agents/analyze/trajectory.json`。
- 第 002 轮：`runs/hstu-shared-method-20261126/rounds/002/plan.json`、`runs/hstu-shared-method-20261126/rounds/002/result.json`、`runs/hstu-shared-method-20261126/rounds/002/evolution.json`、`runs/hstu-shared-method-20261126/rounds/002/agents/analyze/trajectory.json`。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`7e6fcb44741a5bd6f88cd0e169f0037587234af0b961c0a56172df49764d5009`。Git 基准：`1309a489d41ce35eca5ecdd22e9f255c0ca74cf8`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`9f55c25c76763d102a3d62cec1e0c2cce569abb924f15165dbd8f4f821faca3d`。
