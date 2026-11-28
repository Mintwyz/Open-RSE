# WuKong 执行路径优化复验：2026-11-26

状态：**partial，控制器主动结束**。第一轮正式评测和经验更新已完成；第二轮规划期间结束运行，保留全部结果，用于修复已证实的 observer 日志路径交接与证据状态问题。共 **146 次真实调用，全部收到返回**；记忆版本为 1。第二轮首候选还出现参数动作被旧式 changes 全字典比较拒绝的问题，未取得第二轮测量。后续复验最多使用本轮授权 2000 次中的剩余 **1854 次**，不重置原截止时间或追加已知费用上限。

```powershell
.\.venv\Scripts\python.exe -u -m openrse run wukong --executor local --run-dir runs/wukong-optimized-20261126
```

| 配置 | 本次设置 |
| --- | --- |
| 任务与流程 | MovieLens Latest，固定验证 AUC；两轮，每轮两个独立 probe→一个 formal→反馈 |
| 方法与模型 | `explicit_search / probe_screening / training_plan`；`openai/deepseek-v4.1-flash` |
| 总／轮预算 | 2000／1000；已知费用阈值 10，墙钟上限 172800 秒 |
| 子预算 | 筛选共 240，两候选各 120；每种观察累计 24；正式预留 200 及必要反馈额度 |
| 正式交付 | `probe_selection: implementation`；复用已测源码及冻结观察，正式训练和观察重新执行 |
| 框架源码 SHA-256 | `17f5ef44e4d887903d4b0222e6535861525957dd228506af72bae895b1899682` |
| 准备源码 SHA-256 | `5be4fbf46ec0c4bf249ce0cb96b8e8fb4b40f4947240f42beebdddd21b7eedab` |
| 启动前离线回归 | 772 passed / 9 skipped；28/28 实例、20/20 必需任务检查，属于本表源码快照 |

## 已执行结果

| 实验 | 更新数 | AUC | 回执 |
| --- | ---: | ---: | --- |
| baseline | 670 | 0.9619865913115545 | 5 epochs；670 次 optimizer 调用；无未计数更新；`finalizations=[]` |
| probe-001-0 / attempt2 | 20 | 0.9031146816474604 | 参数容量探查；1 epoch；20 次 optimizer 调用，原生收尾 `max_optimizer_steps/completed` |
| probe-001-1 | 20 | 0.9046474292975829 | 学习率 0.002；1 epoch；20 次 optimizer 调用，原生收尾 `max_optimizer_steps/completed`；被选择 |
| exp-001 | 670 | 0.9625048792670732 | 独立 fresh 训练；5 epochs；670 次 optimizer 调用；无未计数更新；`finalizations=[]` |

基线训练 16:49:40–16:53:10，固定评分于 16:53:27 完成。筛选分区已实际建立：240 次，保留 216 次（正式 200＋必要反馈 16）；首候选累计调用上限为 120 次。

两次 probe 均报告 `unaccounted_optimizer_step_calls=0`、`initialization=fresh`。首候选第一次实施因生成的 `__pycache__/__init__.cpython-310.pyc` 超出可写范围被拒绝，在第二次实施中修正；没有把这次拒绝当成训练结果。

## 第一轮正式交接与检查

第一轮共使用 **134 次 API 调用**，正式实验、固定评分、分析、经验整理与更新均完成；第二轮已完成提议生成，最终使用 12 次调用。

| 项目 | 已确认的执行证据 |
| --- | --- |
| 被选提议 | 学习率 0.002；probe-001-1 的 AUC 在两个有效短试验中较高；短试验分数未当成正式分数 |
| 源码交付 | `316e243f3c0e90cbb3bad06320f648208bc101f0aa3b1c3fb5e58fc541306634`；正式工作区复用已验证的被选源码 |
| 正式仓库分析 | `diagnostics.calls=0`，未启动重复仓库探索 Agent；报告保留原 probe 的检查问题供追溯 |
| 正式实现 | 未启动重新改代码的 implementer Agent；仍执行程序检查与 intent 观察，不能将这一步整体称为零调用 |
| 正式执行参数 | `learning_rate=0.002`、fresh；实际 670 次 optimizer 更新、5 epochs，未继承 probe 的 20 步上限；训练源码 hash 与选中 probe 相同 |
| 冻结观察 | 继承 `effective_learning_rate` 与 `training_settings_invariance`；正式报告的 `observation_issues={}`，会重新尝试观察 |
| probe 检查 | 两个 probe 共四条观察均写入 `unresolved.json`，状态 `unavailable`、`passed=null`；各 intent/mechanism 子预算为 24，实际调用均为 0 |
| formal intent 子预算 | `checker:exp-001:intent` 最终生成使用 24 次调用；程序被接受并在新输入上执行，`checker_repairs=0`，没有额外修复调用 |
| 自检入口 | intent 子 Agent 的真实轨迹已调用 `check_support.py --check ... --name effective_learning_rate`；随后正式 observer 也执行了 candidate 和 parent_control |
| formal intent 回执 | 框架发布 `passed=true`，candidate passed、parent_control failed；但合成执行实际失败，见下方证据质量问题，不能据此认定行为验证成立 |
| formal mechanism | 首程序提交后实际运行失败；生成共 23/24 次调用，余下 1 次不足以启动最少需要 2 次调用的修复 Agent，最终 `error/passed=null`，没有重训候选，也未阻断固定评分 |
| 固定评分 | `auc=0.9625048792670732`，相对 baseline 的差值 `+0.0005182879555186704`；同一协议，正式结果晋升为 Champion |

probe 未执行检查的原因需要分开解释。首候选把训练脚本默认规格误当成真实父模型规格，并用“相同 seed 重置后输出一致”论证 dropout 未参与；分析器将其记录为不成立或不足的观察条件。第二候选的分析报告同时含可实现建议，例如“实施时把 model.json 的学习率同步设为 0.002，无需改计划”；当前 `observation_issues` 字符串接口仍把这些建议一并转成了 `unavailable`。因此，probe 的零检查调用不证明检查缓存或生成效率改善。

正式 intent 回执暴露了新的证据质量问题。candidate 与 parent_control 的合成 CPU 子进程均返回 1，`dynamic_completed=false`，错误为深层 synthetic 工作目录中的 `FileNotFoundError`。生成程序将这些错误写入嵌套的 `dynamic_status`，却退回静态源码连线，并显式输出 `status=passed`。父对照因为 model.json 和 execution 参数仍是 0.001 而 failed，框架最终记录整体 passed。这份回执证明配置/静态连线差异成立，**没有证明实际合成执行成功**；该运行版本的检查结果规范化信任程序声明，未识别这个嵌套执行失败。原记录保留，不能把它计为有效行为检查通过或检查缓存收益。

机制程序的失败根因也已定位：它按子 Agent 证据视图的布局读取 `<candidate_artifacts>/logs/training/command.log`；正式输入中的 candidate_artifacts 是实际 `rounds/001/artifacts`，训练日志在另一目录，因此首执行返回 `FileNotFoundError`。该运行版本的统一自检入口已统一解释器、CPU 和环境过滤，**当时日志路径的输入契约尚未统一**。其 `checker-0/failure.json` 与 `unresolved.json` 都被保存，结论为检查错误，不能算科学假设被否定。

## 反馈、记忆与下一轮

分析将“学习率 0.002 不会超过原 Champion”的原假设判为 `unsupported`：实际 AUC 有小幅上升。反馈保留正式数值，同时保留机制检查 `error` 和 intent 动态执行失败的限制，没有将机制不可测改写成机制成立。

经验整理生成一条任务内记忆，条件包括该数据、协议、seed、fresh 初始化和 670 步；记载小幅收益、单次测量限制、机制未核实以及 CPU 动态检查失败。`apply_update` 成功写入 `memory-exp-001`，`memory_version=1`，并写入选择统计。第二轮的 `historical_experience` 实际取回该记忆，当前 Champion 指向 `exp-001`；第二轮提议已经在新 Champion 上生成。这里只证明上下文传递和读取完成，不将单次提升推断为普遍算法结论。

## 此轮已验证与证据局限

已验证：独立两个 probe 的 20 步原生收尾、择优交付、已测源码和研究参数绑定、正式仓库分析零模型调用、跳过重复 implementer、独立 670 步正式训练、检查错误后的固定评分与反馈继续，以及下一轮记忆读取。

原运行的证据局限：probe 的 advisory 与不可测问题被混用；生成 checker 的嵌套执行错误可被其显式 passed 声明掩盖；自检证据视图与正式 observer 的日志路径契约不同。这些通用接口已补修，离线与[新运行复验](wukong_recheck_20261126.md)另行登记，不覆盖本报告的原始证据。此轮没有出现可认定的跨输入检查程序缓存命中，不能据此报告缓存收益或完整机制验证通过。

本地原始证据：`runs/wukong-optimized-20261126/state.sqlite` 的 `result:probe-001-*`、`result:exp-001`、`step:001:analyze_repository`、`execution_plan:exp-001`、`step:001:apply_update`、`method:002:retrieve_knowledge:historical_experience` 及 `budget_scope:main:001:checker:*`；各实验的 `artifacts/training.json`；`rounds/001/agents/001-default-1df3e780224f/submission/trajectory.json`；`rounds/001/research_checks/intent/effective_learning_rate/receipt.json`（checker SHA-256：`c93b49c261bfe9b825114059a209cd0131033d0eba181628ea55998ce46dd399`）；`rounds/001/research_checks/mechanism/training_settings_invariance/checker-0/failure.json` 和同检查的 `unresolved.json`。

本 run 未取得第二轮测量，后续使用新 run 复验。效率以实际调用、重复生成和有效测量耗时衡量；增加授权上限不计为提速。新旧候选及本次基线不同，不作为同输入算法收益或框架成本 A/B。
