# IntSR：最新完成轨迹核对

行为结论：feature_plan 两轮都产出模型评分头改造，明确保留原特征构造，属于实例语义偏离。第二轮零初始化要求与训练前消融判据冲突。论文资料已交付，但决策影响未证实。详见 [实例行为审查](BEHAVIOR_AUDIT.md#intsr)。

运行：`runs/intsr-short-cycle-20261127`。最后事件：2026-11-27T18:46:17+08:00。

任务目标：Improve the equal-weight mean of recommendation and search NDCG@10 on Kindle under the fixed candidate protocol.

结果：baseline **0.03887779** → 第一轮 **0.03986948** → 第二轮 **0.03798822**；指标 `macro_ndcg_at_10`，冠军 `exp-001`。

控制器 completed；API 195 次请求，195 次返回；执行器 `local`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `constrained` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `paper_retrieval` [P] + `task_diagnostics` [M] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `explicit_search` [D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `model_estimate` [D] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `feature_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `default` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `default` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `reflective_summary` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | constrained；2 条任务约束 | constrained；2 条任务约束 |
| 2. `retrieve_knowledge` | 13 条来源 / 3 条诊断；记忆：0 | 13 条来源 / 3 条诊断；记忆：0 |
| 3. `generate_proposals` | 1 个候选；source-1740689f397d826b | 1 个候选；source-f250a496d2d86cda |
| 4. `select_proposal` | source-1740689f397d826b；理由已记录 | source-f250a496d2d86cda；理由已记录 |
| 5. `build_plan` | 冻结 exp-001；1 项观察；执行预算见下文 | 冻结 exp-002；3 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；mini-swe 读取源码、检查执行可行性 | success；mini-swe 读取源码、检查执行可行性 |
| 7. `implement_and_check` | 基础检查 True；改动 models/IntSR.py；动态意图 {'passed': 1} | 基础检查 True；改动 models/IntSR.py；动态意图 {'error': 2} |
| 8. `run_training` | 真实 1500 更新；进程 7.66 分钟 | 真实 1500 更新；进程 7.49 分钟 |
| 9. `evaluate` | macro_ndcg_at_10=0.03986948; rec_ndcg_at_10=0.03860196; search_ndcg_at_10=0.04113701 | macro_ndcg_at_10=0.03798822; rec_ndcg_at_10=0.03877681; search_ndcg_at_10=0.03719962 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=supported | 实测差值 + LLM 假设解释；verdict=unsupported |
| 11. `select_evidence` | exp-001 结果；11 条过程记录 | exp-002 结果；11 条过程记录 |
| 12. `distill_experience` | 1 条 memory；0 条 insight | 1 条 memory；0 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory | 记忆版本 2；context_memory |

### 第 1 轮研究

LLM 提出推荐/搜索分别使用评分头；Agent 改 models/IntSR.py，意图检查通过。推荐分数略降，搜索分数上升，宏平均提升。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "main.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 1500,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：This is the only supplied candidate, so it is selected. Relevance: it targets the fixed-protocol macro NDCG@10 by separating recommendation and search candidate scoring, addressing the fact that both tasks currently share one final scorer; the IntSR and UnifiedSSR source cards support separating task-specific signals while retaining shared encoding. Comparability: the parent baseline was measured on the exact fixed protocol (macro 0.038878, rec 0.038997, search 0.038758) with 1500 optimizer steps and fresh initialization; no candidate measurement exists, so any gain is only a forecast and must…

结果分析摘录：Measured validation effect. Formal candidate improved macro NDCG@10 from 0.0388777891 to 0.0398694847 (+0.0009916955) versus the parent. Search rose from 0.0387583574 to 0.0411370141 (+0.0023786567), while recommendation fell slightly from 0.0389972209 to 0.0386019552 (-0.0003952657). CPU intent evidence observed candidate rec/src routing through distinct candidate-scoring parameter sets, while the parent used one shared scorer, with matching finite [4,4] score shapes. The macro gain is real but driven by search, not uniform across tasks, and is based on one formal candidate run.

### 第 2 轮研究

LLM 依据上轮任务间差异提出共享残差评分分支；Agent 再改 models/IntSR.py。三项动态观察出错，训练和正式评分完成，宏平均下降。

父实验：`exp-001`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "main.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 1500,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Choose this proposal because it directly targets the measured weakness in the champion: exp-001 improved macro NDCG@10 from 0.0388777891 to 0.0398694847, but the gain came from search (+0.0023786567) while recommendation regressed (-0.0003952657). The proposal keeps the champion's task-routed heads and adds a shared candidate-scoring residual branch, aiming to recover cross-task signal for recommendation without discarding search specialization. This is relevant to the fixed goal and preserves the fixed candidate sets, output shape, task-id routing, inference entrypoint and scoring protocol; t…

结果分析摘录：Measured validation effect. Formal candidate macro NDCG@10 was 0.0379882156 versus parent 0.0398694847, a delta of -0.0018812690. Recommendation rose slightly by +0.0001748585 while search fell by -0.0039373965, so the expected macro gain and search preservation were not observed. The rec direction alone is consistent with the hypothesis, but the overall result is a formal loss. Intent and mechanism checks both errored due research-checker budget exhaustion, so the shared-residual mechanism remains unverified.

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 001 formal | `task_routed_head_selection` | passed |
| 002 formal | `shared_residual_scorer_participation` | error |
| 002 formal | `output_contract_invariance` | error |
| 002 formal | `trained_shared_residual_scorer_mechanism` | error |

- 第二轮 intent 脚本将 models.IntSR 模块当作类调用，引发 module.__new__ 类型错误；两项观察共用检查额度并耗尽。机制检查模型对象缺 candidate_scorer_shared，修复额度不足。三个观察仍为 error。
- 第一轮 task_routed_head_selection 通过；每次真实训练 1500 次更新，约 7.5–7.7 分钟。
- paper_retrieval 有来源/哈希记录，但提议证据未证明论文改变决策。feature_plan 确实调用，实际改动为评分头/共享分支，不能据此宣布独立特征方法验收完成。
- 未选择 historical_experience；第二轮直接消费当前 champion 的效果分析，不等同于调用该检索实例。

## 原始证据位置

- `runs/intsr-short-cycle-20261127/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/intsr-short-cycle-20261127/final/summary.json`。
- 第 001 轮：`runs/intsr-short-cycle-20261127/rounds/001/plan.json`、`runs/intsr-short-cycle-20261127/rounds/001/result.json`、`runs/intsr-short-cycle-20261127/rounds/001/evolution.json`、`runs/intsr-short-cycle-20261127/rounds/001/agents/analyze/trajectory.json`。
- 第 002 轮：`runs/intsr-short-cycle-20261127/rounds/002/plan.json`、`runs/intsr-short-cycle-20261127/rounds/002/result.json`、`runs/intsr-short-cycle-20261127/rounds/002/evolution.json`、`runs/intsr-short-cycle-20261127/rounds/002/agents/analyze/trajectory.json`。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`78b57ad229a8c4c36decba82fcdcb57e3ab3f7f0f8e93a5632e2c4ea789ab395`。Git 基准：`166471b195648605dcf20904fc05a6b7d28181d5`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`e0125408af3e9d227f74bbf65986f6b05d732d3c46020a0dc5d0b84192eadd86`。
