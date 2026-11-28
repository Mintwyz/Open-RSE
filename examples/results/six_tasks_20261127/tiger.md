# TIGER：最新完成轨迹核对

行为结论：解码改动与观察基本吻合；诊断从 NDCG/Recall 比值判定主要瓶颈的推理过强，分群只覆盖预置的 short/long。详见 [实例行为审查](BEHAVIOR_AUDIT.md#tiger)。

运行：`runs/5d367a10f352`。最后事件：2026-11-25T22:08:00+08:00。

任务目标：Improve TIGER full-catalog Beauty NDCG@10 under the selected training and decoding protocol.

结果：baseline **0.01718261** → 第一轮 **0.01914062** → 第二轮 **0.02144051**；指标 `ndcg_at_10`，冠军 `exp-002`。

控制器 completed；API 218 次请求，218 次返回；执行器 `local`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `open` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `task_diagnostics` [M] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `evidence_reasoning` [D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `model_estimate` [D] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `decoding_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `default` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `default` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `segment_diagnostics` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `reflective_summary` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | open；2 条任务约束 | open；2 条任务约束 |
| 2. `retrieve_knowledge` | 11 条来源 / 4 条诊断；记忆：0 | 11 条来源 / 4 条诊断；记忆：0 |
| 3. `generate_proposals` | 1 个候选；decode-dedup-codes-and-rank-2024 | 1 个候选；round-002-history-conditioned-code-representative |
| 4. `select_proposal` | decode-dedup-codes-and-rank-2024；理由已记录 | round-002-history-conditioned-code-representative；理由已记录 |
| 5. `build_plan` | 冻结 exp-001；3 项观察；执行预算见下文 | 冻结 exp-002；4 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；mini-swe 读取源码、检查执行可行性 | success；mini-swe 读取源码、检查执行可行性 |
| 7. `implement_and_check` | 基础检查 True；改动 evaluate.py；动态意图 {} | 基础检查 True；改动 common.py, evaluate.py；动态意图 {'passed': 1} |
| 8. `run_training` | 固定 checkpoint 准备，无优化器重训；进程 0.01 分钟 | 固定 checkpoint 准备，无优化器重训；进程 0.01 分钟 |
| 9. `evaluate` | mrr_at_10=0.01359899; ndcg_at_10=0.01914062; ndcg_at_5=0.01410023; recall_at_10=0.03760676; recall_at_5=0.02191119 | mrr_at_10=0.01658921; ndcg_at_10=0.02144051; ndcg_at_5=0.01839879; recall_at_10=0.03715959; recall_at_5=0.02776908 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=supported | 实测差值 + LLM 假设解释；verdict=supported |
| 11. `select_evidence` | exp-001 结果；11 条过程记录 | exp-002 结果；11 条过程记录 |
| 12. `distill_experience` | 1 条 memory；0 条 insight | 1 条 memory；0 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory | 记忆版本 2；context_memory |

### 第 1 轮研究

LLM 提议按 semantic code 去重，先给不同 code 各分配一个推荐位置；Agent 修改 evaluate.py。固定 checkpoint，完整 22,363 用户验证。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": null,
  "initialization": null,
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：This is the only supplied proposal, and it is grounded in observed evidence rather than speculation. The frozen-checkpoint probe on the same protocol reports mean_distinct_codes_at_10 = 6.058 and catalog_valid_beam_fraction = 0.9449, while the parent recommend loop emits items per-item greedily from decode_beams, so multiple slots can be consumed by the same code before distinct decoded codes are exhausted. Deduplicating to at most one item per distinct code first, then filling remaining slots, directly targets that measured code collapse and should expose more distinct catalog regions in the …

结果分析摘录：Measured validation effect. Task-defined groups scored with the fixed task evaluator. Formal validation over 22,363 users shows the candidate improved all reported metrics versus the parent. Primary ndcg_at_10 increased from 0.0171826 to 0.0191406 (delta +0.0019580), and recall@10 increased from 0.0326879 to 0.0376068. Both fixed short- and long-history segments improved ndcg_at_10. Mechanism evidence shows mean_distinct_codes_at_10 = 9.9928 and the emission contract passed (670,890 generated beams = 22,363 × 30), consistent with the code-diversification mechanism. The hypothesized popularity cost was not observed: mean_recommended_popularity…

### 第 2 轮研究

LLM 提议按用户历史选择同一 code 内的代表物品；Agent 修改 common.py、evaluate.py。NDCG@10 继续上升，Recall@10 略降。

父实验：`exp-001`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": null,
  "initialization": "pretrained",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Select the sole proposal, which is well matched to the measured state of the champion. exp-001 already validated code-level deduplication: ndcg_at_10 rose from 0.01718261224835231 to 0.019140616155522584 (+0.0019580039071702728), recall_at_10 from 0.03268792201404105 to 0.03760676116800071, and every reported formal metric improved, with both fixed history-length segments positive (short +0.0015760489681948438, long +0.002353977775144532). Crucially, the mechanism evidence shows mean_distinct_codes_at_10 = 9.992845324866968, i.e. breadth of distinct decoded codes is essentially saturated at th…

结果分析摘录：Measured validation effect. Task-defined groups scored with the fixed task evaluator. Formal validation over 22,363 users shows the candidate improves primary NDCG@10 from 0.019140616155522584 to 0.0214405139222398 (delta +0.002299897766717216) versus the parent. MRR@10, NDCG@5 and Recall@5 also improve, while Recall@10 decreases slightly by 0.00044716719581451. Both fixed history-length segments improve NDCG@10 (short +0.0015516280032026805; long +0.003075631347599358), though their Recall@10 deltas are slightly negative. Mechanism checks support a history-conditioned within-code representative change: 40/40 compared decoded codes changed re…

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 001 formal | `emission_contract` | passed |
| 001 task_preflight | `decoding` | passed |
| 001 task_preflight | `parent_ranking` | passed |
| 002 formal | `emission_contract_cpu` | passed |
| 002 formal | `history_conditioned_representative_change` | passed |
| 002 task_preflight | `decoding` | passed |
| 002 task_preflight | `parent_ranking` | passed |

- 7 项计划观察均有对应证据：3 项动态研究观察通过，另 4 项由任务的 decoding_preflight 执行。不能只数 research_checks 目录就判定漏检。
- 两轮 parent_ranking 的 mismatched_users 都为 0；正常解码改变排名的用户分别为 189/200、200/200。checkpoint 哈希保持一致，run_training 在这里是固定权重准备，不是重训。
- segment_diagnostics 实际仅使用历史长度 short/long 固定分群。receipt 的 definition_id 写作 hstu-fixed-segments-v1，与 TIGER 名称不一致；分群来源和数值可追溯，但标识应整理。
- 没有选择 historical_experience：知识包的 memories 两轮均为空；第二轮仍能利用当前 champion 的测量与研究上下文，不能描述为检索历史经验。

## 原始证据位置

- `runs/5d367a10f352/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/5d367a10f352/final/summary.json`。
- 第 001 轮：`runs/5d367a10f352/rounds/001/plan.json`、`runs/5d367a10f352/rounds/001/result.json`、`runs/5d367a10f352/rounds/001/evolution.json`、`runs/5d367a10f352/rounds/001/agents/analyze/trajectory.json`。
- 第 002 轮：`runs/5d367a10f352/rounds/002/plan.json`、`runs/5d367a10f352/rounds/002/result.json`、`runs/5d367a10f352/rounds/002/evolution.json`、`runs/5d367a10f352/rounds/002/agents/analyze/trajectory.json`。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`fe9d182db1324ea2d2fdb9529580e5eb6e06a8db09e11a20620d00bc2d77a1d6`。Git 基准：`719a5944cc93a7977082b4003068ac88cd22bbba`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`731170652070e9db7e1e716ba0a2005901725eca01d3b3720ee8a4d7f0adeb07`。
