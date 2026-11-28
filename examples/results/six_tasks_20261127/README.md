# 六任务最新完成轨迹：2026-11-27 核对

**实例是否按要求行动，见 [28 实例行为审查](BEHAVIOR_AUDIT.md)。** 已确认 IntSR 的特征规划实际变成模型评分头改造；HSTU 诊断遗漏已有测量；部分观察与初始化/对照要求不一致。以下 28/28 是调用覆盖，不是行为全部通过。

六项任务各完成两轮正式研究，156 个主步骤检查点均为 success，顺序符合 WORKFLOW 的 13 步；208 个原子方法回执与各自运行时实例 ID、版本、harness 一致。六条轨迹合计调用 28/28 个研究实例。

后续配置精简已从 HSTU、WuKong、OneTrans 默认组合移除空的 paper_retrieval，IntSR 保留，当前六任务配置并集仍为 28。本目录描述历史运行实际选择，原记录未改写；当前配置以 WORKFLOW 表为准。

这里只把有证据的调用和交接记为完成。辅助观察错误、方法行为证据不足单列；28/28 有回执不等于 28 个效果全部验收通过。本次只读取既有记录、整理文档，没有启动 API 或 GPU 实验。

## 选取的六条轨迹

按每类任务的最后事件时间，选取控制器 completed、两份正式候选均评分成功的真实 API 运行。OneTrans 使用 continuation，并链接原始基线谱系。

| 任务 | 运行目录 | 完成时间（北京时间） | 基线 → 第一轮 → 第二轮 | 冠军 | API 请求 |
| --- | --- | --- | --- | --- | --- |
| [TIGER](tiger.md) | `5d367a10f352` | 2026-11-25 22:08:00 | 0.01718261 → 0.01914062 → 0.02144051 | exp-002 | 218 |
| [HSTU](hstu.md) | `hstu-shared-method-20261126` | 2026-11-26 21:10:30 | 0.06550961 → 0.06577806 → 0.06363277 | exp-001 | 152 |
| [WuKong](wukong.md) | `wukong-shared-method-20261126` | 2026-11-26 22:21:24 | 0.96133717 → 0.96200421 → 0.96250488 | exp-002 | 307 |
| [RankMixer](rankmixer.md) | `rankmixer-short-cycle-20261127-main` | 2026-11-27 17:41:10 | 0.74895748 → 0.74534715 → 0.74640791 | baseline | 116 |
| [IntSR](intsr.md) | `intsr-short-cycle-20261127` | 2026-11-27 18:46:17 | 0.03887779 → 0.03986948 → 0.03798822 | exp-001 | 195 |
| [OneTrans](onetrans.md) | `onetrans-short-cycle-20261127-continued` | 2026-11-27 20:05:53 | 0.52559852 → 0.56186323 → 0.52373311 | exp-001 | 107（原运行另 12） |

TIGER/HSTU/IntSR 指标分别为 NDCG@10、NDCG@10、推荐与搜索宏平均 NDCG@10，其余为 AUC。TIGER 使用固定权重解码，其他五项真实训练。六条记录来自不同工作树版本，不能作为同一最新源码的六项复验。

## 主要发现

- 流程结构正确：均完成提议、执行、自进化；WuKong 的 4 个 20 更新 probe 位于选择器内部，每轮交付一个正式提议。
- 跨轮消费有证据：HSTU、WuKong、RankMixer、OneTrans 第二轮读取首轮记忆；OneTrans 还实际读取首轮策略哈希。TIGER、IntSR 没选历史经验检索，使用 champion 与研究上下文。
- 六任务正式主路径动态观察合计 9 passed、7 error、1 unavailable；WuKong probe 另有 1 passed、3 error；TIGER 任务级前置观察另有 4 passed。三种口径分开，避免漏数或重复。
- 新三任务主要问题是检查器生成中的导入、证据字段和父对照处理。OneTrans 的父对照没有对应 override，被处理为不可测；下一步应修正通用检查语义。
- 28/28 调用不等于行为全验收：IntSR feature_plan 交付评分头改造；论文是否影响决策无直接证据；非空 research_tools 规则未被后续轮消费；在线 research_model 没有独立质量验证。
- WuKong 20 步 probe 不能识别早停 patience 的长期作用；其结果说明短期可运行性与相对短训效果，正式收益依靠正式实测。

## 28 个研究实例的实际调用覆盖

各列任务均有两轮原子实例回执。公共 default 和固定权重 decoding_plan 另有记录，不计入 28。

| 步骤 | 实例 | 有回执的任务 |
| --- | --- | --- |
| `analyze_result` | `effect_analysis` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `analyze_result` | `hypothesis_analysis` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `analyze_result` | `segment_diagnostics` | [TIGER](tiger.md) |
| `apply_update` | `context_memory` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `apply_update` | `research_model` | [OneTrans](onetrans.md) |
| `apply_update` | `research_tools` | [OneTrans](onetrans.md) |
| `apply_update` | `selection_statistics` | [WuKong](wukong.md) |
| `build_plan` | `feature_plan` | [IntSR](intsr.md) |
| `build_plan` | `model_plan` | [HSTU](hstu.md) |
| `build_plan` | `training_plan` | [WuKong](wukong.md), [RankMixer](rankmixer.md), [OneTrans](onetrans.md) |
| `distill_experience` | `facts_only` | [RankMixer](rankmixer.md) |
| `distill_experience` | `reflective_summary` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `distill_experience` | `reusable_methods` | [RankMixer](rankmixer.md) |
| `evaluate` | `fixed_protocol` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `generate_proposals` | `evidence_reasoning` | [TIGER](tiger.md), [HSTU](hstu.md) |
| `generate_proposals` | `explicit_search` | [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md) |
| `generate_proposals` | `learned_generation` | [OneTrans](onetrans.md) |
| `implement_and_check` | `intent_verification` | [HSTU](hstu.md) |
| `resolve_scope` | `constrained` | [IntSR](intsr.md) |
| `resolve_scope` | `open` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [OneTrans](onetrans.md) |
| `retrieve_knowledge` | `historical_experience` | [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [OneTrans](onetrans.md) |
| `retrieve_knowledge` | `paper_retrieval` | [HSTU](hstu.md), [WuKong](wukong.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `retrieve_knowledge` | `task_diagnostics` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `run_training` | `mechanism_verification` | [HSTU](hstu.md) |
| `select_evidence` | `process_feedback` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `select_evidence` | `result_feedback` | [TIGER](tiger.md), [HSTU](hstu.md), [WuKong](wukong.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `select_proposal` | `model_estimate` | [TIGER](tiger.md), [HSTU](hstu.md), [RankMixer](rankmixer.md), [IntSR](intsr.md), [OneTrans](onetrans.md) |
| `select_proposal` | `probe_screening` | [WuKong](wukong.md) |

## 阅读与复核

六份任务文档分别包含 13 步实例与接口、两轮交接、计划预算、真实更新、观察状态和证据路径。[evidence.json](evidence.json) 保留运行源码与数据库哈希、步骤键和原子回执索引，没有复制模型和数据。

当前流程见 [WORKFLOW.md](../../../WORKFLOW.md)；本轮三任务的动作与耗时见上方各任务报告。后续架构整理与复验进度另见 [后续六任务报告](../refactor_20261127.md)。`evidence.json` 中的原始证据位置以仓库根目录为基准，完整运行保留本地；公开摘要不能替代原始轨迹。
