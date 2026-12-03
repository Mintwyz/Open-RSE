# 在 OpenRSE 上复现 RecRSI 和 EvoRec

两套配置都用 OpenRSE 的 HSTU 任务、Amazon Beauty 数据和全库 NDCG@10。论文方法注册到现有步骤，由 YAML 的 `methods` 选择。基线、研究轮次、训练任务、检查点和结果导出沿用框架原来的入口。这次复现的验证目标是把两篇论文的核心流程在 HSTU 上跑通。 [方法注册](__init__.py) · [框架架构](../../../README.md#框架架构)

## RecRSI

1. `recrsi_batch` 读取父版本的 probe 指标、历史短训结果和 HSTU 源码，每轮提出三个组件不同的候选。
2. `recrsi_ranking_trials` 在已有短训筛选器上加了一次父版本参照。父版本和候选使用相同的初始化种子和短训预算。短训用最后一步权重在 probe 用户上打分，按候选的 NDCG@10 选出一个方案，父版本的短训分数作为参照。
3. 正式训练复用获选候选的确切源码，从同一随机种子重新开始。HSTU 用原生逐 epoch 验证在 probe 用户上选权重，再在独立的 select 用户上评分。正式候选的 select NDCG@10 增益大于 `0.0001` 时才晋升。
4. `recrsi_trial_memory` 保存提案、短训分数和晋升决定，供下一轮生成提案时使用。

`validation_split: probe_select` 通过用户 ID 的稳定哈希将验证用户分到五个桶。两个桶给 probe，两个给 select，余下一个留出。预测进程收到用户和历史，评分端单独读取该组的真实标签。短训和正式评分使用同一个 HSTU 评分器。 [RecRSI 论文](https://arxiv.org/abs/2610.39352) · [方法实现](recrsi.py) · [用户划分](../tasks/autorse/views.py) · [任务配置](../../../configs/tasks/hstu_recrsi.yaml)

## EvoRec

1. `evorec_research` 根据近期轨迹、适用的研究技能和一份本地 HSTU 论文知识卡提出假设。`evorec_code` 把适用的工程和诊断技能放进现有代码 Agent 的上下文。
2. 每轮结束后，`evorec_periodic_skills` 把假设、代码差异、日志摘要、指标和结果判定写入现有 Memory。成功、退步和执行失败的轨迹都可以留下。
3. 每五轮从近期轨迹提炼一批技能。技能必须引用这批记录中已有的 `memory_id`。更新器用同类别词项的 Jaccard 相似度和 `0.6` 阈值决定合并、修订或新增，并发布可供下一轮读取的技能库。 [EvoRec 论文](https://arxiv.org/abs/2606.28368) · [方法实现](evorec.py) · [任务配置](../../../configs/tasks/hstu_evorec.yaml)

## 本地运行与结果

两次本地运行使用同一个 **96 用户的 Beauty 切片**，从这些用户的训练历史构建了 606 件物品的推荐目录。CPU 上实际执行了 HSTU 的训练和评分。提案、代码编辑和技能提炼使用脚本化 Agent 响应，工作台里的模型标识是 `local/scripted-validation`。每次基线和正式训练都跑了 **2 个 epoch**，batch size 为 48，共 4 次优化器更新。

| 任务 | 完成的研究流程 | 正式评测用户 | 目标在推荐目录中 | Top‑10 命中 | 基线 → 最终 NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| RecRSI | 1 轮研究，父版本和 3 个候选各短训 1 步，正式评测 1/1 | 41（select） | 4 | 0 | 0.0 → 0.0 |
| EvoRec | 正式评测 6/6，第 5 轮产出 2 条技能，第 6 轮的研究和代码步骤都收到适用技能 | 96 | 14 | 0 | 0.0 → 0.0 |

切片的推荐目录只包含这 96 个用户训练历史中的物品。RecRSI 有 37 个、EvoRec 有 82 个真实目标落在目录外，无法进入推荐结果。目录内的目标在这次训练预算下也没有进入 Top‑10，所以两项的 NDCG@10 都是 0，最终均保留了基线。这组结果验证了短训到正式训练的交接、技能库的写入和读取，以及工作台的结果展示。评估推荐效果需要目标覆盖更充分的数据和单独的对照实验。

本次产物保存在本地 `runs/hstu-recrsi-2epochs/` 和 `runs/hstu-evorec-2epochs/`。每轮的 `artifacts/training.json` 记录了实际 epoch 和优化器步数，`final/epoch-check.json` 汇总了验证结果，`final/report.md` 保存各实验得分。EvoRec 的技能库位于 `policies/exp-005/evorec_skills.json`。 [RecRSI 工作台](http://127.0.0.1:8517/?run=hstu-recrsi-2epochs&round=1&node=run_training) · [EvoRec 工作台](http://127.0.0.1:8517/?run=hstu-evorec-2epochs&round=5&node=apply_update)

## 启动仓库配置

从仓库根目录执行下面的命令可以预览每套配置使用的步骤。

```sh
openrse run --config configs/tasks/hstu_recrsi.yaml --plan
openrse run --config configs/tasks/hstu_evorec.yaml --plan
```

按仓库说明准备模型 API 和 HSTU 环境后，去掉 `--plan` 即可用真实 Agent 启动。RecRSI 模板默认是 4,000 步短训和 26,000 步正式训练。要在本地做 2‑epoch 检查，可在原配置同目录创建副本，设 `scenario.device: cpu`，把 RecRSI 正式步数设为两遍数据的 batch 数并给 probe 设置更小的步数。EvoRec 可以设 `scenario.execution.max_epochs: 2`，保留至少六轮研究以观察技能传递。上面的 96 用户切片与脚本化 Agent 是本地烟测设置。 [环境准备](../../../README.md#安装) · [API 配置](../../../README.md#api-配置) · [工作台说明](../../../README.md#配置与工作台)
