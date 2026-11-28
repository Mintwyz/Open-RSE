# RankMixer：最新完成轨迹核对

行为结论：候选比较和首轮经验消费有效；第二轮 warmup 实现不满足冻结的首步 lr 判据。反思建议改按峰值打分，必须作为新检查契约，不能据此认证旧观察通过。详见 [实例行为审查](BEHAVIOR_AUDIT.md#rankmixer)。

运行：`runs/rankmixer-short-cycle-20261127-main`。最后事件：2026-11-27T17:41:10+08:00。

任务目标：Improve RankMixer validation AUC on the fixed Criteo-5M split.

结果：baseline **0.74895748** → 第一轮 **0.74534715** → 第二轮 **0.74640791**；指标 `auc`，冠军 `baseline`。

控制器 completed；API 116 次请求，116 次返回；执行器 `docker`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `open` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `historical_experience` [P] + `task_diagnostics` [M] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `explicit_search` [D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `model_estimate` [D] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `training_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `default` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `default` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `facts_only` [P] + `reflective_summary` [D] + `reusable_methods` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | open；0 条任务约束 | open；0 条任务约束 |
| 2. `retrieve_knowledge` | 9 条来源 / 3 条诊断；记忆：0 | 12 条来源 / 3 条诊断；记忆：memory-exp-001, memory-exp-001-2, memory-exp-001-3 |
| 3. `generate_proposals` | 2 个候选；source-2bc722b582c46264; source-a9f8a3c02113f1e2 | 2 个候选；source-b4f23c3f31b81ece; source-cf0ab626b4b15614 |
| 4. `select_proposal` | source-a9f8a3c02113f1e2；理由已记录 | source-cf0ab626b4b15614；理由已记录 |
| 5. `build_plan` | 冻结 exp-001；0 项观察；执行预算见下文 | 冻结 exp-002；2 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；mini-swe 读取源码、检查执行可行性 | success；mini-swe 读取源码、检查执行可行性 |
| 7. `implement_and_check` | 基础检查 True；改动 无源码改动，参数实验；动态意图 {} | 基础检查 True；改动 config.yaml, train.py；动态意图 {'error': 1} |
| 8. `run_training` | 真实 400 更新；进程 11.20 分钟 | 真实 400 更新；进程 11.30 分钟 |
| 9. `evaluate` | auc=0.74534715 | auc=0.74640791 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=unsupported | 实测差值 + LLM 假设解释；verdict=unsupported |
| 11. `select_evidence` | exp-001 结果；11 条过程记录 | exp-002 结果；11 条过程记录 |
| 12. `distill_experience` | 1 条 memory；2 条 insight | 1 条 memory；2 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory | 记忆版本 2；context_memory |

### 第 1 轮研究

LLM 比较梯度裁剪与降低 dense lr 两案，选择 lr_dense=0.0005；通过实际启动参数落实，源码可不变。正式 AUC 低于基线。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 400,
  "parameters": {
    "lr_dense": 0.0005
  },
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Choose the lr_dense=0.0005 config override because it directly tests the only exposed allowed alternative under the identical formal protocol and can be consumed without source edits, reducing execution and compatibility risk. Baseline evidence is the measured AUC 0.7489574779842267 from experiment:baseline:validation; task:rankmixer-criteo5m:source-facts shows lr_dense=0.0005 is permitted, and source:52129323ba4c27653f31c8f203d73d60368a464c4fe6725162ff0db0f19450de:train.py shows RMSprop uses cfg['lr_dense']. This yields a clean, attributable test of whether reducing dense updates helps or hur…

结果分析摘录：Measured validation effect. Under the fixed formal protocol, the candidate with lr_dense=0.0005 achieved AUC 0.7453471541520474 versus parent AUC 0.7489574779842267, a delta of -0.0036103238321792963. Lowering the dense learning rate did not improve formal validation AUC and was slightly worse. The requested override was observed at the candidate's first RMSprop optimizer step (lr=0.0005), while the parent used lr=0.001; both completed 400 optimizer steps. The overfitting premise behind the hypothesis was not directly established by the supplied evidence, and the formal outcome is a negative delta.

### 第 2 轮研究

读取首轮 3 条经验，LLM 比较裁剪和调度，选择 20 步 warmup 后 cosine；Agent 修改 train.py、config.yaml。正式 AUC 仍低于基线。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": 400,
  "parameters": {},
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：The schedule proposal is better grounded in supplied evidence. The parent formal AUC is 0.7489574779842267 (experiment:baseline:validation), while exp-001 showed lr_dense=0.0005 reduced AUC to 0.7453471541520474 (delta -0.0036103238321792963), so dense-LR reduction is not supported. memory-exp-001 records that StepLR did not fire within the 400-step formal budget (~1855 steps/epoch), making the current schedule effectively constant; source-cf0ab626b4b15614 directly tests per-step warmup plus cosine decay over those 400 steps while keeping the parent initial lrs. The gradient-clipping alternati…

结果分析摘录：Measured validation effect. Under the fixed formal protocol, the candidate using a per-step warmup plus cosine learning-rate schedule achieved AUC 0.7464079114468986 versus parent AUC 0.7489574779842267, a delta of -0.002549566537328185. Both runs completed 400 optimizer steps and 800 optimizer-step calls; candidate and parent training/validation command receipts returned success. The candidate's first RMSprop lr was observed as 5e-05 and first Adagrad lr as 0.0005, while the parent's first steps were 0.001 and 0.01, so the initial optimizer lrs differed. The formal metric decreased, so the hypothesis that this schedule would improve final AU…

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 002 formal | `per_step_lr_schedule_applied` | error |
| 002 formal | `schedule_participates_in_training` | error |

- 第二轮意图检查额度耗尽；机制脚本读缺失键 first_step 后修复额度不足。两项保持 error，未阻断正式评分和反馈。
- 每次训练实际 400 次更新，约 11 分钟；同一更新有两个优化器调用，不能误算成 800 次训练更新。
- 第二轮 historical_experience 返回首轮 3 条经验，选择理由引用 memory-exp-001。facts_only、reflective_summary、reusable_methods 各有回执；没有独立控制实验验证可复用方法质量。

## 原始证据位置

- `runs/rankmixer-short-cycle-20261127-main/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/rankmixer-short-cycle-20261127-main/final/summary.json`。
- 第 001 轮：`runs/rankmixer-short-cycle-20261127-main/rounds/001/plan.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/001/result.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/001/evolution.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/001/agents/analyze/trajectory.json`。
- 第 002 轮：`runs/rankmixer-short-cycle-20261127-main/rounds/002/plan.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/002/result.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/002/evolution.json`、`runs/rankmixer-short-cycle-20261127-main/rounds/002/agents/analyze/trajectory.json`。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`78b57ad229a8c4c36decba82fcdcb57e3ab3f7f0f8e93a5632e2c4ea789ab395`。Git 基准：`166471b195648605dcf20904fc05a6b7d28181d5`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`fc9f08bb421a4ffd24b3ee4ad610fd463c5ed1b619b74038daf881a5d6d4e25b`。
