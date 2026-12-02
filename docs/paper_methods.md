# RecHarness 与 VirtualMLE 方法实例

两篇论文的研究机制通过 OpenRSE 的方法注册表接入 Proposal 和 Evolution，训练、固定评测、源码探索与实现继续复用 Execution。新增 7 个步骤级方法实例；一篇论文由多个实例和现有方法共同组成。

## 方法与步骤

| 论文 | 模块 / 步骤 | 方法标识 | 行为 |
| --- | --- | --- | --- |
| RecHarness | Proposal / generate_proposals | recharness_routed | 先按各方向的 Beta 后验进行 Thompson Sampling，再在选定方向生成提案。 |
| RecHarness | Proposal / select_proposal | recharness_group | 同父模型、同资源限制的候选串行训练评测，返回已测胜者的计划引用。 |
| RecHarness | Evolution / select_evidence | recharness_group_feedback | 收集组内所有候选的结果与过程证据，包含失败候选。 |
| RecHarness | Evolution / apply_update | recharness_feedback | 将奖励归回方向，更新后验和实验经验；管理结构跳跃的临时分支及延迟接受。 |
| VirtualMLE | Proposal / retrieve_knowledge | virtualmle_memory | 在任务诊断之外读取本任务近期轨迹，并按骨干和适用标签检索长期规则。 |
| VirtualMLE | Evolution / distill_experience | virtualmle_reflection | 每轮反思，在会话最后一轮形成带来源、证据和限制的认知摘要。 |
| VirtualMLE | Evolution / apply_update | virtualmle_memory | 保存短期轨迹，导出可供其他任务检索的长期摘要。 |

同名 `virtualmle_memory` 在两个不同步骤中分别注册。方法按框架的步骤目录归档：

| 实现文件（相对 `src/openrse/`） | 方法类 |
| --- | --- |
| proposal/methods/generation.py | RoutedGenerator |
| proposal/methods/selection.py | GroupSelector |
| proposal/methods/knowledge.py | HierarchicalMemory |
| evolution/methods/evidence.py | GroupEvidence |
| evolution/methods/distillation.py | ReflectionDistiller |
| evolution/methods/updates.py | BanditFeedback、MemoryUpdater |

两模块各自的 `methods/__init__.py` 注册上述实例，`methods.build_registry()` 统一汇总。跨模块的状态键、状态读取与记忆数据契约放在 `research_state/`，论文方法组合与共享执行限制由 `config.py` 校验。Execution 继续使用原有方法，无额外论文方法注册入口。

## 使用

从仓库根目录按 README 安装框架和任务依赖，配置自己的模型服务及 GPU 解释器，然后运行：

```sh
openrse run --config configs/papers/recharness_hstu_beauty.yaml --plan
openrse run --config configs/papers/virtualmle_hstu_beauty.yaml --plan
openrse run --config configs/papers/recharness_hstu_beauty.yaml
openrse run --config configs/papers/virtualmle_hstu_beauty.yaml
```

`--plan` 只解析和预览。实际运行会调用配置中的模型服务，并准备任务数据、执行训练。示例模型沿用原 HSTU 配置的通用模型名；使用其他服务时修改 `model.model_name`，凭据沿用原框架配置方式。

两份示例均为全部训练用户、最多 50 epoch、保留任务早停，并执行基线加两轮研究。RecHarness 每轮两个候选，VirtualMLE 每轮一个候选；两份配置的计算量不同。训练上限与 Agent 研究轮数分别由 `scenario.execution.max_epochs` 和 `budget.max_rounds` 控制。

## RecHarness 配置

`recharness` 块启用论文协议，需要同时选择该论文的四个方法，`proposal_count` 至少为 2，并使用 source 模式。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| arms | optimization、regularization、capacity、architecture | 方向 ID、方向约束指令，以及是否为结构跳跃方向。 |
| stagnation_window | 2 | 判断搜索停滞的历史窗口。 |
| stagnation_threshold | 0 | 窗口内平均效用改进低于或等于该值时视为停滞。 |
| retune_rounds | 1 | 结构分支接受前的后续调优轮数。 |
| jump_margin | 0.00001 | 接受结构分支所需的最小改进量。 |

正常候选共享研究父模型与资源限制。组内优势按有效候选计算，正奖励还要求不低于父模型；执行失败按失败归因。每组状态幂等发布，断点恢复不会重复累计奖励。

结构跳跃先保留临时分支，经过调优窗口后决定接受或回退。全局冠军与临时研究父模型分别维护。两轮示例通常不足以触发完整停滞与跳跃过程；需要观察该过程时应增加研究轮数，为调优窗口留出空间。

方向对应的计划方法应与修改对象一致：宽度或层数等模型结构修改应使用 `model_plan`，优化器或学习率修改使用 `training_plan`。示例统一选择 `training_plan`，不保证所有配置方向与该规划实例都语义匹配；使用时需按研究范围调整方向或规划方法。

## VirtualMLE 配置与经验导入

`virtualmle` 块需要同时选择分层检索、反思和记忆更新三个方法。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| backbone | hstu | 筛选长期经验所用的骨干标识。 |
| context_tags | [sequential_recommendation] | 当前任务适用标签。 |
| short_window | 8 | 输入下一轮的近期轨迹条数。 |
| long_memory_paths | [] | 其他会话导出的认知摘要路径，相对 YAML 所在目录解析。 |

短期轨迹按 task 与 protocol 隔离。长期规则仅在骨干匹配、规则 conditions 为当前 context_tags 的子集时返回。导入的是待验证的条件化经验，来源任务的分数保留其原始协议，不作为目标任务的成绩。

例如，在已有目标任务配置中添加：

```yaml
virtualmle:
  backbone: hstu
  context_tags: [sequential_recommendation]
  short_window: 8
  long_memory_paths:
    - ../../runs/source-run/policies/exp-002/virtualmle/cognition.json
```

示例路径须替换为实际存在的摘要；其他数据集需要相应的任务适配与固定评测协议。

## 状态产物与范围

RecHarness 在 `rounds/<round>/recharness-group.json` 保存组内计划和结果，在 `policies/<experiment>/recharness.json` 保存后验、奖励与跳跃状态。VirtualMLE 在 `policies/<experiment>/virtualmle/short_memory.json` 保存轨迹，最后一轮另导出 `cognition.json`。

本实现保留论文核心机制，采用单 GPU 串行候选组、单个结构跳跃方向和单条临时分支；未迁移 RecHarness 作者实现中的组合方向、互斥组或分盆后验。VirtualMLE 使用带适用条件的认知规则进行迁移。跨数据集收益和论文完整成绩表不在本实现的声明范围内。

框架配套改动包括可选配置与方法注册、提案归因元数据、已测计划复用、组实验执行入口、临时研究父模型、共享预算约束，以及对应的预算 / harness / 计数和收据支持。原六份任务 YAML 保持不变；运行时仍需按任务验证兼容性。

## 论文与作者实现

- [RecHarness](https://arxiv.org/abs/2607.29241)，核心方法及公式 9–17；[作者代码](https://github.com/6lyc/RecHarness/tree/74a927fefaf7d120c52b6e3a0809958bd33984f0)。
- [VirtualMLE](https://arxiv.org/abs/2606.03221)，方法第 3 节；[作者代码](https://github.com/cst20/VirtualMLE-is-all-you-need-to-Recommend/tree/0dddad62a1b86ae5c347f872c4a876b3c8c13d32)。
