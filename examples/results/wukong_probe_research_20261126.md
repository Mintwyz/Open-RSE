# WuKong 短试验筛选：2026-11-26 运行记录

**结果：`partial`。** 基线和两个独立短试验完成，选择器选出第一项候选；正式计划生成后，本轮剩余额度无法满足执行预留，停止在正式仓库分析之前。没有正式候选分数，没有第 2 轮或跨轮记忆更新。以下为本次原始运行记录，不将离线回归、短试验与正式研究结果混记。

## 启动与版本

本次实际启动命令，在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -u -m openrse run wukong --executor local --run-dir runs/wukong-probe-20261126
```

| 项目 | 本次设置 |
| --- | --- |
| 任务 | MovieLens Latest，改进 WuKong 的固定验证集 AUC |
| 配置 | `configs/tasks/wukong_movielenslatest.yaml`；只有 `main` 阶段，不要求先完成 `estimate` |
| 研究方式 | 每轮生成 2 个候选，`probe_screening` 分别短试验后选择；正式计划使用 `training_plan` |
| 研究预算 | 2 轮；总计最多 1000 次模型调用，每轮最多 500 次；已知费用上限 10，墙钟上限 172800 秒 |
| 子 Agent | 最多 80 次调用、1200 秒；框架最多 3 次候选执行尝试 |
| 模型 | `openai/deepseek-v4.1-flash`，已接通的 OpenAI 兼容 API |
| 任务环境 | Windows，RTX 5070 Laptop GPU，Python 3.10.16，PyTorch 2.7.0+cu128 |
| 框架 Git HEAD | `1309a489d41ce35eca5ecdd22e9f255c0ca74cf8` |
| 实际框架源码 SHA-256 | `1225601adec1605cce8b7bf7b729f0748f05d694a707b17a03214263db1473ff` |
| 实际总调用 | 473 次：472 次正常返回、1 次 timeout provider_error；费用均未知 |
| 结束时间 | 2026-11-26 14:49:23；首个步骤记录 13:17:51，相隔约 91 分 32 秒 |

Git HEAD 之外的开发改动由上述源码摘要标识。运行期间没有修改框架源码。调用费用在第三方账本中未知，`known_cost=0` 不表示免费。

启动前的离线验证为 **728 passed / 9 skipped**，统一验证脚本为 **28/28 实例、20/20 必需任务检查**。这两项证明离线行为回归通过，实际 API/GPU 结果另列如下。

运行结束后的通用环境修复完成后，最终全量回归为 **730 passed / 9 skipped（306 秒）**，离线验收仍为 **28/28、20/20**。日志为 `build/wukong-final-env-20261126.log`、`build/wukong-offline-env-20261126.log`。这次回归与 CPU 补验没有新建 API 运行。

## 已执行的链路

基线完成训练和固定验证，记录 **670 次更新，AUC 0.9615236007575514**。第 1 轮的任务诊断使用 mini-swe，随后 `explicit_search` 经结构化模型调用生成 2 个候选；选择器开始分别执行短试验，没有先生成正式候选计划。

| 实验 | 类型 | 实际更新数 | AUC | 状态 |
| --- | --- | ---: | ---: | --- |
| `baseline` | 基线 | 670 | 0.9615236007575514 | 完成 |
| `probe-001-0` | 短试验 | 20 | 0.9065649589801347 | 完成，两次执行尝试 |
| `probe-001-1` | 短试验 | 20 | 0.9046474292975829 | 完成，两次执行尝试 |
| `exp-001` | 正式实验 | 未训练 | 无 | 计划已交付；`analyze_repository` 因预留额度不足停止 |
| 第 2 轮 | 研究轮 | 未执行 | 无 | 未开始 |

第一项候选由模型提出：在可编辑的 WuKong 源码内加入约 0.1 的内部 dropout，不依赖启动器的 `--dropout` 默认值。Agent 实际修改模型源码，加入 embedding 和压缩特征 dropout；这是源码实验。**20 步短试验与 670 步基线的分数不能直接用于判定该改动的正式收益。** 当前分析回执的假设结论为 `inconclusive`。

第二项候选将 `model.json` 的学习率由 0.001 改为 0.002；成功训练回执确认实际学习率为 0.002、更新数为 20。它也遇到短预算下没有 checkpoint 的问题，随后由 Agent 修复。两个候选在同一 20 步短试验预算下比较，选择器以较高的短试验 AUC 选出 `probe-001-0`，没有将该分数晋升为冠军。

## 第一项短试验：耗时与调用

从短试验规划开始的 **13:23:45** 到结果分析完成的 **14:10:33**，共 **46 分 48 秒，273 次模型调用**。其中 271 次来自下表的子 Agent，另外 2 次分别用于结构化规划和结果分析。连同该轮前序诊断与候选生成，完成第一项短试验时累计 282 次调用。

| 子任务 | 调用 | Agent 墙钟时间 |
| --- | ---: | ---: |
| 仓库分析 | 19 | 2 分 48 秒 |
| 首次实现 | 21 | 3 分 30 秒 |
| 首次意图检查器生成 | 31 | 4 分 33 秒 |
| 训练失败后的源码修复 | 47 | 6 分 41 秒 |
| 修复后意图检查器生成 | 48 | 9 分 25 秒 |
| 意图检查器第 1 次修复 | 26 | 3 分 53 秒 |
| 意图检查器第 2 次修复 | 29 | 5 分 33 秒 |
| 训练后机制检查器生成 | 50 | 5 分 47 秒 |

研究观察的生成和修复占 **184 次调用，约 67.4%**。实际训练命令第一次失败耗时约 39 秒，修复后成功耗时约 47 秒；主要开销来自 Agent 探索与检查器生成，而非 GPU 训练。

轨迹中已确认的额外开销包括：仓库分析时猜错模型文件、层文件和证据 checkpoint 路径；首次实现的合成测试遇到 checkpoint 维度不匹配和自写脚本 `KeyError`；检查器多次拆读上下文、读取框架检查协议，并重复构造合成输入。第二次实现还需查阅框架预算执行方式，定位首次训练失败。这些属于真实轨迹中的诊断和试错。

第二项短试验从 **14:10:33** 的规划开始到 **14:48:35** 的结果完成，共 **38 分 2 秒、189 次调用**。其子任务为仓库分析 12 次、首次实现 10 次、首次意图检查器 38 次、训练修复 53 次、修复后意图检查器 74 次；另有规划和结果分析各 1 次。74 次调用包含一次 API timeout 及后续重试。

两项短试验共 462 次调用。全程研究观察消耗 **296 次，约占总调用的 62.6%**；前序诊断与提议生成消耗 9 次，正式规划消耗 2 次。GPU 训练不是本轮主要耗时。

## 失败、修复与观察

**训练失败与修复。** 共享执行请求要求最多 20 步，实际完整 epoch 为 134 batch。训练在首次内部评测之前截断，原 `fit()` 没有保存 checkpoint，结束后重载权重时发生 `FileNotFoundError`。框架把失败交给同一候选的实现 Agent；它在可编辑模型源码内补充截断 epoch 后的评测路径。第二次训练的 `training.json` 明确记录 `steps=20`，随后固定评测完成。

| 研究观察 | 本次记录 | 实质 |
| --- | --- | --- |
| `internal_dropout_intent` | `passed`，检查器修复 2 次 | 合成测量确认 embedding 训练期零值比例约 0.0992，eval 稳定；同时发现压缩特征 dropout 被重复应用，有效零值比例约 0.1894 |
| `trained_dropout_participation` | `unavailable` | 计划没有明确父 checkpoint 应结合父源码还是候选源码重建，检查器无法确认冻结的父行为 |
| `inference_dropout_invariance` | `failed` | 检查进程导入 Polars 时发生 `unknown feature flag: 'sse3'`，未完成推理不变性测量 |

最后一项不是测出了推理随机性。通用 observer 环境白名单未保留 Windows 的 `PROCESSOR_ARCHITECTURE` / `PROCESSOR_ARCHITEW6432`；所选 Python 3.10 的 `platform.machine()` 依赖这些变量，Polars 因而无法识别 CPU。Agent 自检保留了公开系统环境，同一解释器下能够运行。生成的检查脚本将该异常捕获并报告为 `failed`，因此没有触发检查器执行错误的自动修复。

第二项候选的 `learning_rate_config_change` 也记录为 `failed`：JSON 比较已经确认 0.002 和其余键一致，但合成模型构造同样受 `sse3` 环境异常影响，无法完成动态确认。

上述研究观察没有阻断有效训练和固定评测；失败与缺失证据保留在结果反馈中。第一项短试验 `status=success` 表示执行和测量完成，不表示全部研究观察通过。

## 正式交付与最终停止边界

14:48:35，`probe_screening` 返回所选提议、`probe-001-0` 的 ID、源码摘要和实际证据。正式规划器读取了短试验反馈，要求先纠正重复应用 dropout 的实现，再以 fresh 初始化执行正式训练；未将 20 步上限带入正式计划。

14:49:23，正式计划生成完成。随后 `analyze_repository` 的预算分配拒绝启动，原因是 `Insufficient model calls for repository analysis and implementation`，作用域为 `completion_reserve`。本轮已经使用 473/500 次调用，剩余 27 次；全运行的 1000 次额度仍剩 527 次。**本次是单轮执行预留不足，不是总调用额度用尽。** 正式实现、训练、评测、反馈整理均未执行，控制器以 `budget_exhausted` 收尾为 `partial`。

最终冠军仍为基线，AUC 仍为 **0.9615236007575514**，`memory_version=0`。本次真实验证了独立短试验、候选失败后修复、依据短试验选择，以及研究观察失败后继续评测；没有验证正式收益、两轮闭环或全部短试验失败后的跨轮反馈。后者目前只有离线回归证据。

## 运行结束后的离线环境补验

运行结束后，仅在 `src/openrse/runtime/environment.py` 的 observer 环境白名单补齐两个 Windows 架构变量，新增 stdlib 环境回归 **2 passed**。随后使用原检查脚本、原输入和原模型产物，在 CPU 上离线回放；**没有 API 调用，没有启动 GPU 实验或训练**。脚本、输入、原源码和产物摘要均保持一致，回放结果另存，不覆盖原运行回执。

| 原检查与回放范围 | 离线结果 |
| --- | --- |
| `inference_dropout_invariance` 原 candidate 输入 | `passed=true`；64 行和 37 行合成输入均返回完整预测，两次 eval 输出一致，dropout 在 eval 为恒等操作。此次没有新增父对照，只证明候选输入回放通过，不登记完整观察通过 |
| `learning_rate_config_change` 原 candidate 输入 | `passed=true`；实际构造的 Adam 学习率为 0.002，前向输出有限 |
| `learning_rate_config_change` 原 parent_control 输入 | 进程正常完成，`passed=false`，符合负对照预期；实际 Adam 学习率为 0.001 |

补验确认 `sse3` 问题来自 observer 环境缺失，修复后原检查能够执行；它没有补上正式候选训练或两轮研究。原运行仍为 `partial`，原观察 `failed` 记录保留。完整补验摘要为 `build/wukong-observer-replay-20261126/summary.json`。

## 后续核验与最小优化

1. **已完成：** observer 架构变量修复、2 项 stdlib 环境回归和上述离线原检查回放；原运行失败记录保留。
2. 将检查器的导入或环境异常标为不可测证据，避免当作机制被证伪；保留反例检查和有限修复。
3. 短试验分配调用额度时，为选中候选的正式执行预留明确预算；复用已经验证的仓库定位和检查依据，避免观察生成耗尽单轮额度。不是只增加总调用上限。
4. 在开展研究前确认所选短预算能够产出 checkpoint，减少同一基础执行问题在多个候选上重复修复。
5. 检查结果和摘要必须保持 `probe` 类型；本次结果分析模型仍使用过 `formal_metric` 字样，不能据此升级证据等级。

本轮不自动新增 API 运行；正式候选和两轮反馈仍待后续验证。离线补验另记，不改写本次终态。

## 证据位置

本地原始记录位于 `runs/wukong-probe-20261126/`：`state.sqlite`、`runtime_manifest` 状态、`acceptance.request.json`、`rounds/000/artifacts/training.json`，以及 `rounds/001/experiments/probe-001-0/` 的 `result.json`、`attempts/2/artifacts/training.json` 和 `attempts/2/research_checks/`。启动前检查日志为 `build/wukong-release-20261126.log`、`build/wukong-offline-final-20261126.log`。

此公开摘要不包含密钥、checkpoint、预测数据或完整模型轨迹。
