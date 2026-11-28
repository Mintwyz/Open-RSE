# WuKong 新版阶段契约与反思闭环：2026-11-26

**状态：completed。** 4 个独立 probe、2 个正式候选均完成训练和固定评分，两轮反馈完成，记忆版本 2。共 **307 次 API 请求**：306 次返回、1 次 provider_error；10,502,884 tokens，307 次费用未知。Champion 为 `exp-002`，AUC **0.9625048792670732**，相对本次基线 **0.9613371650345733** 增加 **0.001167714232499839**。

本次取得新版真实闭环证据，但不是全部研究观察通过：检查回执中有 2 项 passed、4 项 error；第二轮选中方案没有声明独立 intent/mechanism 观察。第二轮正式训练也比父版本多了 402 次更新，不能解释为等训练量下的独立算法收益。

## 配置与版本

| 项目 | 实际记录 |
| --- | --- |
| Run | `runs/wukong-shared-method-20261126` |
| 任务 | 正式 `configs/tasks/wukong_movielenslatest.yaml`；本机 Python/GPU，两轮，每轮两个短试验后交付一个正式候选 |
| 目标 | 在固定 MovieLens Latest 数据划分和评分协议下改进 WuKong 验证 AUC |
| 模型 | `openai/deepseek-v4.1-flash` |
| 框架源码 SHA-256 | `7e6fcb44741a5bd6f88cd0e169f0037587234af0b961c0a56172df49764d5009`，与 PR #7 当前本地源码一致 |
| 方法身份 | 源码方法 `+source.7`；反思 `reflective_summary` 为 `2+source.7`，使用 direct_llm |
| 反思 prompt SHA-256 | `6a58926f6cd826b1cd206277562a104a4aff56e4d5800c34b30685a88feed5b7` |
| 调用上限 | 总计 2000、每轮 1000；筛选池 240，每个候选 120；同实验同种观察 24；正式预留 200 |
| 其他预算 | 墙钟上限 172800 秒；已知费用上限 10，第三方未知费用单独记录 |
| 时间范围 | Asia/Shanghai，首个基线步骤 21:12:15 至最后反馈步骤 22:21:24，约 69 分 9 秒；不含此前准备时间 |

运行清单的 Git 字段仍为启动时 HEAD `1309a48`，本次按源码内容指纹确认使用了随后收入 PR #7 的实现，不能仅凭 HEAD 将其归为旧版运行。常规启动入口保持：

```powershell
.\.venv\Scripts\python.exe -m openrse run wukong --executor local
```

## 实际研究链路

| 实验 | 研究改动 | 实际 optimizer steps | 固定评分 AUC | 结果 |
| --- | --- | --- | --- | --- |
| baseline | LR 0.001、rank-k 24、patience 3 | 670 | 0.9613371650345733 | 正式起点 |
| probe-001-0 | rank-k 24 改为 32 | 20 | 0.903257342787668 | 有效短试验，未选中 |
| probe-001-1 | LR 0.001 改为 0.002 | 20 | 0.9045151808273312 | 首轮选中 |
| exp-001 | 继承 probe-001-1 的实现与参数，独立正式训练 | 670 | 0.9620042116450093 | 比基线高 0.0006670466104359285，晋升并写入反馈 |
| probe-002-0 | 在首轮 Champion 上将 patience 3 改为 6 | 20 | 0.9045151808273312 | 第二轮选中 |
| probe-002-1 | 在首轮 Champion 上将 batch-size 10000 改为 5000 | 20 | 0.884476459370221 | 有效短试验，未选中 |
| exp-002 | 继承 probe-002-0 的参数，独立正式训练 | 1072 | 0.9625048792670732 | 比 exp-001 高 0.0005006676220639106，最终 Champion |

首轮 LR 方案同时修改了 `model.json`，执行命令与首次成功 Adam 更新均记录 LR 0.002。第二轮的源码版本与首轮 Champion 相同，研究干预来自实际执行参数；框架接受纯参数实验。所有实验各有一条执行 attempt，未出现候选重训修复。

两次正式执行均记录“复用已测 probe”，仓库分析 Agent 调用为 0，没有新的正式实现 Agent 调用。正式训练独立进行，未把 20 步 probe 权重当作正式训练结果。

第二轮提议输入含 `memory-exp-001`，提议引用该记忆；最后两次 `apply_update` 分别产生记忆版本 1 和 2，并写入 selection_statistics。此证据说明记忆被传入并引用，不是启用／禁用记忆的因果对照。

## 阶段契约和研究观察

`probe-002-0` 的分析明确指出：20 步不足以触发 patience 3/6 的长期差别，父模型 670 步及正式 AUC 只提供背景。该局限进入 `observation_issues`，候选继续训练和评分，没有被误判为不可执行。

`probe-002-1` 同样保留比较局限：固定 20 次更新时，batch-size 5000 的数据暴露量约为 10000 的一半。等更新次数不代表等数据量，短试验排序不证明正式排序可靠。

| 实验／观察 | 原始结果 | 解释 |
| --- | --- | --- |
| probe-001-0，`rank_k_32_participates` | error | 检查生成用尽 24 次局部额度；未证实机制 |
| probe-001-1，`lr_0p002_intent` | error | 已用 19/24 次，剩余额度不满足最小启动预留；未证实意图检查 |
| probe-001-1，`lr_0p002_optimizer_participation` | passed | 候选首个 Adam 更新 LR 0.002，父对照 LR 0.001；零脚本修复 |
| exp-001，`lr_0p002_intent` | error | 同样受局部额度与最小启动条件限制；没有因此重训 |
| exp-001，`lr_0p002_optimizer_participation` | passed | `program_reused_from` 指向 probe 检查程序；候选和父对照重新执行，正式检查生成调用为 0 |
| probe-002-1，`batch_size_consumption` | error | 检查生成用尽 24 次局部额度；未证实 batch-size 机制 |
| probe-002-0、exp-002 | 无独立观察 | 冻结计划的 observations 为空，不能登记为 intent/mechanism 通过 |

上述 2 passed / 4 error 按实验观察回执计数；同一 LR 机制在 probe 与 formal 各测一次。检查器失败没有抹去有效评分，错误证据进入分析与反思。

机制检查生成程序的摘要沿用了 “probe” 字样，正式输入实际是 670 步；父对照摘要也包含日志／回执一致性诊断。表中保留回执判定，不能扩展为检查器语义已全面验收。反思记录区分了实际 AUC、检查器 error、未证实机制及短试验局限；第二轮也明确记录无独立观察以及额外 402 次更新。

## 调用与保留问题

首轮 186 次请求，第二轮 121 次。按角色：诊断 15、提议 2、计划 6、仓库分析 95、实现 71、研究检查 110、结果分析 6、反思 2，共 307。研究检查约占 35.8%，其局部额度仍多次触顶。

唯一 provider_error 位于 `probe-002-0-analyze`，为 HTTP 500 / upstream_service；记录一次 provider_retry，随后完成。没有人工重开终态或恢复原运行的事件；一次请求重试通过不等于已经验收进程中断后的自动恢复。

本次已证明：最新阶段契约在真实 WuKong 中允许四个短试验执行，选中实现交付独立正式训练，检查程序复用后重测，纯参数实验及跨轮反馈完成。仍待验证：检查生成成本和成功率、空观察计划的研究覆盖、model_estimate 的真实成对决策、IntSR 论文消费、当前 HSTU 两轮及全部 28 项独立行为对照。

本次基线和方案与旧复验不同，307 次不能直接与旧运行 203/473 次作效率结论。第二轮 patience 改动使正式训练从 5 epoch／670 步延长到 8 epoch／1072 步；本次 AUC 差值只属于该固定验证协议下的观察，尚无等算力或重复运行对照。

## 证据位置

本机 `runs/wukong-shared-method-20261126/` 的 `state.sqlite`、`budget/state.sqlite`、`acceptance.json`、`config.resolved.yaml`、`methods.resolved.json`、各实验 `artifacts/{execution,training,protocol}.json`、`research_checks/` 和冻结计划。源码指纹与汇总从只读状态库核对；启动日志为 `build/wukong-shared-method-20261126.log`。本报告不提交凭据、权重、原始预测或完整 Agent 轨迹，不重写任何原运行记录。
