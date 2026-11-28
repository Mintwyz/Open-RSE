# WuKong 证据交接补修复验：2026-11-26

状态：**completed，2026-11-26 19:10:25 完成两轮**。两个正式候选均训练、评分并写入反馈，记忆版本 2。共 **203 次 API 请求**：200 次返回、3 次 provider_error；总 token 6,020,050，203 次费用未知。Champion 为首轮候选，AUC **0.9630448194954159**，基线 **0.9619865913115545**，差值 **+0.001058228183861365**。第二轮曾断网，在原 run 恢复后完成；源码、预算与截止时间均未改变。

| 项目 | 本次设置 |
| --- | --- |
| Run | `runs/wukong-recheck-20261126` |
| 正式任务配置 | `configs/tasks/wukong_movielenslatest.yaml`，本机 Python/GPU；两轮、每轮两个独立短试验后交付一个正式候选 |
| 模型 | `openai/deepseek-v4.1-flash`，读取本机已保存凭据 |
| 框架源码 SHA-256 | `491d7d4570364fa689363cb8d03ebd0b860d4362a686763ef203e76af02915b4` |
| 本次调用上限 | 1854；每轮 1000。前一验证运行已用 146，本次授权合计不超过 2000 |
| 子预算 | 筛选累计 240，按候选数均分；每种观察累计 24；正式预留 200 及必要反馈 |
| 截止时间 | 新账本 `1795855712.6759927`，早于原授权 `1795855772.243287`；没有重新延长 |
| 已知费用上限 | 沿用 10；第三方未知费用另记，不能当成免费 |
| 启动前验证 | 全量 799 passed / 11 skipped，离线 28/28 实例与 20/20 必需任务检查；优化器释放 CPU 子进程测试另行 2 passed |

日常启动格式仍为：

```powershell
.\.venv\Scripts\python.exe -m openrse run wukong --executor local
```

本次为继承同一授权的剩余额度，使用由正式配置生成的本地覆盖文件启动：

```powershell
.\.venv\Scripts\python.exe -u -m openrse run --config build/wukong-recheck-remaining-20261126.yaml --executor local --run-dir runs/wukong-recheck-20261126
```

## 复验重点

1. 请求参数、配置快照、实际 argv、导出模型信息和 optimizer 首次成功更新分别提供来源，避免把声明默认值当成父模型实测值。
2. 参数与训练预算观察直接读取哈希绑定的事实；自检和正式检查读取同一日志／元数据接口，不猜 artifact 布局。机制需要时仍可合成输入、前向或干预。
3. 分析意见作为 advisory，实施后重新观察。动态运行错误不能被静态回退写成 passed；明确的预期异常负对照保留。
4. 标准 bytecode 不引发重复研究修复；参数动作按实际执行参数核对。选中 probe 的实现交付 formal，正式训练独立进行，检查程序复用后重新测量当前输入。
5. 按阶段记录实际调用、局部预算耗尽、重复生成次数和训练步数。增加预算不作为效率改善证据。

原始证据保留于该 run 的 `state.sqlite`、`budget/state.sqlite`、`acceptance.json`、各实验 `artifacts/training.json`、`research_checks/` 和 agent 轨迹。启动日志为 `build/wukong-recheck-20261126.log`；前一运行结果与证据局限见[旧复验报告](wukong_optimized_20261126.md)。

## 最终链路与结果

| 实验 | 实际训练步数 | AUC / 结果 | 首个问题与下游 |
| --- | --- | --- | --- |
| baseline | 670 | 0.9619865913115545 | 固定评分，作为正式对照 |
| probe-001-0 | 20 | 0.9052765002578312 | 有效测量，选中后交付首轮正式训练 |
| probe-001-1 | 未训练 | build_plan 失败 | `selected_action_mismatch`；该提议同时含 model_json_set 与 execution_parameters，失败的两份原始规划响应未持久化，不能断言具体输出形状 |
| exp-001 | 670 | 0.9630448194954159 | intent passed；mechanism 因局部预算为 error；评分及首轮反馈完成，成为 Champion |
| probe-002-0 | 未训练 | analyze_repository 判为 infeasible | 计划文本要求匹配父版本 670 步和正式比较，执行阶段实际是 20 步 probe；分析器将证据局限当作执行阻碍 |
| probe-002-1 | 20 | 0.9073789270304653 | 有效测量；机制检查 passed，无修复，选中后交付第二轮正式训练 |
| exp-002 | 670 | 0.9597571066818259 | 机制检查 passed，无修复；`program_reused_from` 证明复用了已有检查程序，候选与父对照均重新执行；第二轮反馈完成，未晋升 |

短试验分数只用于同阶段筛选，不与 670 步基线直接比较收益。本次证明两个正式候选及跨轮反馈闭环完成；局部 probe 失败和首轮检查 error 均保留。总调用数不能直接证明同输入成本目标已经达到；Champion 的差值属于本次固定验证协议的结果。

## 运行结束后的通用修复

旧运行完成后，框架新增共享 `experiment_purpose`：规划前明确阶段、有效预算、比较目的及硬约束，公共解析器与实际执行使用同一默认值。不可行结论需逐项绑定硬约束和文件证据；父模型 670 步不能成为 20 步 probe 的最低要求。另补齐两种 harness 的候选事实传递、选中参数继承、冻结观察和有意义的纠正反馈。没有修改 WuKong 专属 adapter。

在本次旧复验结束时，新契约仅进行了离线回归；本报告的源码 SHA-256 和真实结果仍对应表中旧快照。随后独立的[新版 WuKong 运行](wukong_shared_method_20261126.md)补上了阶段契约与共享反思的真实闭环证据，不改写本报告的结果。回归结果见 [TESTING.md](../../TESTING.md#发布回归)。

## 断网恢复记录

- 停止时 121 次请求：118 次返回、3 次 provider_error；没有未决请求。首轮另一个 probe 因 `selected_action_mismatch` 规划失败，原失败记录保留，未将其改成成功。
- 恢复前核对源码指纹一致、第二轮提议和 probe 计划已冻结、失败仓库分析没有改源码或启动训练。原总上限 1854、已用 121、剩余 1733；候选已用 6/120、筛选已用 6/240，所有预算和截止时间继续累计。
- 原数据库、预算数据库、失败回执和分析器完整日志备份至 `recoveries/network-20261126-185005/`。仅归档并重开六条 provider 失败衍生状态；成功步骤、方法输入、计划、调用记录、正式指标和经验不变，审计事件为 `network_recovery_authorized`。
- 使用既有 `openrse resume --run-dir runs/wukong-recheck-20261126` 恢复。第二轮 scope、知识、提议和计划显示 cached；从 `probe-002-0 / analyze_repository` 继续。基线和第一轮没有重训。
- 18:50:29 时运行状态 running，累计 123 次请求；恢复后的首个 API 请求已正常返回，19:10:25 最终完成。恢复日志为 `build/wukong-resume-20261126.log`。本次是有审计的人工重开失败边界，尚未实现网络错误后的自动断点恢复。
