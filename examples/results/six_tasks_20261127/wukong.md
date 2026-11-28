# WuKong：最新完成轨迹核对

行为结论：短试验筛选动作符合要求，但 20 更新没有验证早停 patience 的长期机制；收益统计已写入，当前 probe_screening 没有显式消费入口。paper_retrieval 两轮均为空。详见 [实例行为审查](BEHAVIOR_AUDIT.md#wukong)。

运行：`runs/wukong-shared-method-20261126`。最后事件：2026-11-26T22:21:24+08:00。

任务目标：Improve WuKong validation AUC on MovieLens Latest under the fixed data split.

结果：baseline **0.96133717** → 第一轮 **0.96200421** → 第二轮 **0.96250488**；指标 `auc`，冠军 `exp-002`。

控制器 completed；API 307 次请求，306 次返回；执行器 `local`。

## 13 步与实际实例

P=程序，D=直接结构化 LLM，M=mini-swe 工具循环。训练由程序启动，M 用于按计划生成研究检查。取运行时保存的实例清单，default 已展开。

| # | 步骤 | 实例及执行方式 | 输入 → 输出 | 两轮回执 |
| --- | --- | --- | --- | --- |
| 1 | `resolve_scope` | `open` [P] | `ScopeInput` → `ScopeSpec` | success / success |
| 2 | `retrieve_knowledge` | `paper_retrieval` [P] + `task_diagnostics` [M] + `historical_experience` [P] | `KnowledgeInput` → `KnowledgeBundle` | success / success |
| 3 | `generate_proposals` | `explicit_search` [D] | `GenerateInput` → `ProposalBatch` | success / success |
| 4 | `select_proposal` | `probe_screening` [P] | `SelectInput` → `Selection` | success / success |
| 5 | `build_plan` | `training_plan` [D] | `PlanInput` → `PlanDetails` | success / success |
| 6 | `analyze_repository` | `default` [M] | `RepositoryInput` → `AgentTaskResult` | success / success |
| 7 | `implement_and_check` | `default` [M] | `ImplementationInput` → `ImplementationResult` | success / success |
| 8 | `run_training` | `default` [P + M 检查] | `TrainingInput` → `TrainingResult` | success / success |
| 9 | `evaluate` | `fixed_protocol` [P] | `EvaluationInput` → `metrics` | success / success |
| 10 | `analyze_result` | `effect_analysis` [P] + `hypothesis_analysis` [D] | `AnalysisInput` → `ResultAnalysis` | success / success |
| 11 | `select_evidence` | `result_feedback` [P] + `process_feedback` [P] | `EvidenceInput` → `EvidenceBundle` | success / success |
| 12 | `distill_experience` | `reflective_summary` [D] | `DistillInput` → `DistilledExperience` | success / success |
| 13 | `apply_update` | `context_memory` [P] + `selection_statistics` [P] | `UpdateInput` → `UpdateReceipt` | success / success |

两轮均按以上 13 步顺序完成；原子实例 ID、版本、harness 与保存的实例清单一致。步骤 success 与动态观察通过分别计数。

## 两轮实际交接

| 步骤 | 第一轮 | 第二轮 |
| --- | --- | --- |
| 1. `resolve_scope` | open；0 条任务约束 | open；0 条任务约束 |
| 2. `retrieve_knowledge` | 10 条来源 / 3 条诊断；记忆：0 | 11 条来源 / 3 条诊断；记忆：memory-exp-001 |
| 3. `generate_proposals` | 2 个候选；source-292a7c3e8ca35f72; source-7ef42f06862d2d5c | 2 个候选；source-53e15cb31c3ccdb5; source-37e2a86ffbb49ad0 |
| 4. `select_proposal` | source-7ef42f06862d2d5c；选中 probe-001-1 | source-53e15cb31c3ccdb5；选中 probe-002-0 |
| 5. `build_plan` | 冻结 exp-001；2 项观察；执行预算见下文 | 冻结 exp-002；0 项观察；执行预算见下文 |
| 6. `analyze_repository` | success；复用选中 probe 仓库证据 | success；复用选中 probe 仓库证据 |
| 7. `implement_and_check` | 基础检查 True；改动 model.json；动态意图 {'error': 1} | 基础检查 True；改动 无源码改动，参数实验；动态意图 {} |
| 8. `run_training` | 真实 670 更新；进程 3.73 分钟 | 真实 1072 更新；进程 5.67 分钟 |
| 9. `evaluate` | auc=0.96200421 | auc=0.96250488 |
| 10. `analyze_result` | 实测差值 + LLM 假设解释；verdict=supported | 实测差值 + LLM 假设解释；verdict=supported |
| 11. `select_evidence` | exp-001 结果；21 条过程记录 | exp-002 结果；21 条过程记录 |
| 12. `distill_experience` | 1 条 memory；0 条 insight | 1 条 memory；0 条 insight |
| 13. `apply_update` | 记忆版本 1；context_memory, selection_statistics | 记忆版本 2；context_memory, selection_statistics |

### 第 1 轮研究

LLM 生成 rank-k=32 与 learning-rate=0.002 两案；选择器各跑 20 更新，按 probe AUC 选择学习率方案，再以正式预算训练。

父实验：`baseline`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {
    "learning-rate": 0.002
  },
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Best measured score among 2 valid probes

结果分析摘录：Measured validation effect. Candidate learning-rate 0.002 achieved formal validation AUC 0.9620042116450093 versus parent AUC 0.9613371650345733, a gain of 0.0006670466104359285. This supports the proposed improvement in this formal run. A candidate mechanism check passed: the first recorded optimizer step was Adam with lr=0.002 versus parent lr=0.001, with other recorded champion settings unchanged. The intent check errored because the research-checker cumulative call budget was exhausted, so its config-preservation claim remains unverified. Plateau escape and stability are not directly established.

### 第 2 轮研究

LLM 生成 early-stop-patience=6 与 batch-size=5000 两案；各跑 20 更新，选择 patience=6。正式训练 1072 更新，得分继续提高。

父实验：`exp-001`。LLM 计划中的 ExecutionSpec：

```json
{
  "entrypoint": "train.py",
  "initialization": "fresh",
  "max_epochs": null,
  "max_evaluation_users": null,
  "max_optimizer_steps": null,
  "parameters": {
    "early-stop-patience": 6
  },
  "timeout_seconds": null,
  "training_user_limit": null
}
```

null 字段由任务协议提供默认值；是否执行以真实训练回执为准。

选择器理由摘录：Best measured score among 2 valid probes

结果分析摘录：Measured validation effect. Measured formal validation effect for exp-002: candidate early-stop-patience 6 achieved AUC 0.9625048792670732 versus parent AUC 0.9620042116450093, a gain of 0.0005006676220639106 under the fixed max-direction protocol. The candidate ran 8 training epochs and 1072 optimizer steps, while the parent ran 5 epochs and 670 optimizer steps. Candidate argv and runtime config record early-stop-patience 6 versus parent 3, with the other recorded champion settings unchanged. This supports the proposed small AUC improvement in this single formal run, but direct plateau-escape evidence, repeated-run stability, and mechanism c…

## 选择器内部短试验

| 独立实验 | 实际更新 | probe AUC | 是否进入正式计划 |
| --- | --- | --- | --- |
| probe-001-0 | 20 | 0.90325734 | 否 |
| probe-001-1 | 20 | 0.90451518 | 是 |
| probe-002-0 | 20 | 0.90451518 | 是 |
| probe-002-1 | 20 | 0.88447646 | 否 |

每个 probe 的事件均为 analyze_repository → implement_and_check → run_training → evaluate → analyze_result，位于本轮 select_proposal 的 running/success 之间。

## 观察状态与发现

| 轮次/实验 | 观察 | 状态 |
| --- | --- | --- |
| 001 formal | `lr_0p002_intent` | error |
| 001 formal | `lr_0p002_optimizer_participation` | passed |
| probe-001-0 | `rank_k_32_participates` | error |
| probe-001-1 | `lr_0p002_intent` | error |
| probe-001-1 | `lr_0p002_optimizer_participation` | passed |
| probe-002-1 | `batch_size_consumption` | error |

- 4 个 probe 都有独立 ID、真实 20 次更新和评分，发生在本轮正式 build_plan 完成之前；两轮各交付 1 个提议。
- 20 步尚未触发早停，patience=6 的 probe AUC 与上一轮学习率 probe 相同。短试验筛掉较差 batch-size 方案，但没有证明 patience 的长期收益；收益来自正式实测。
- 辅助检查：正式路径 1 passed / 1 error，probe 路径 1 passed / 3 error。第二轮正式计划 observations 为空，不能表述为所有研究机制均已动态验证。
- selection_statistics 写入两轮统计文件；历史记忆被第二轮引用。统计更新回执本身不能证明统计已改变后续选择。

## 原始证据位置

- `runs/wukong-shared-method-20261126/state.sqlite`：`step:<round>:<step>` 与 `method:<round>:<step>:<instance>`。
- `runs/wukong-shared-method-20261126/final/summary.json`。
- 第 001 轮：`runs/wukong-shared-method-20261126/rounds/001/plan.json`、`runs/wukong-shared-method-20261126/rounds/001/result.json`、`runs/wukong-shared-method-20261126/rounds/001/evolution.json`。
- 第 002 轮：`runs/wukong-shared-method-20261126/rounds/002/plan.json`、`runs/wukong-shared-method-20261126/rounds/002/result.json`、`runs/wukong-shared-method-20261126/rounds/002/evolution.json`。

原始 runs/ 产物保留本地，本目录不复制 checkpoint、数据或完整上下文。[evidence.json](evidence.json) 提供可复核索引。

运行源码 SHA-256：`7e6fcb44741a5bd6f88cd0e169f0037587234af0b961c0a56172df49764d5009`。Git 基准：`1309a489d41ce35eca5ecdd22e9f255c0ca74cf8`；该值不代表工作树无修改。

SQLite 快照 SHA-256：`1f191944f0d907970f094a7fcf4714bdea9378ee8d29edc6bacd3ab783101e48`。
