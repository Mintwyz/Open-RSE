# 六任务实例行为审查

审查日期：2026-11-27。使用 [轨迹索引](README.md) 中同一组六条已完成运行。只读取源码、冻结计划、原子方法输入输出、实际训练和检查回执，没有新增 API/GPU 实验。

**结论：13 步运行完整，但实例行为没有全部达到设计要求。** 已确认 IntSR 的 feature_plan 发生领域偏离；部分检查问题来自计划矛盾与对照语义；部分知识和更新实例没有真正触发或没有下游消费。与此同时，实测参数传递、独立评分、效果计算、经验回流，以及 OneTrans 第二轮的模型引导生成都有具体行为证据。

## 判断口径

- **动作符合**：本次输入触发了该方法应有的动作，输出与实际产物吻合。算法分数下降不自动算方法执行错误。
- **部分符合**：核心动作有证据，但存在局部错误、要求未落实或结论越界。
- **动作偏离**：实际研究动作不属于选定方法要求，或输出建议与冻结契约冲突。
- **未触发**：实例被调用，但本次没有足够输入执行它的实质动作，例如资料列表为空。
- **已产出、未验证消费**：更新或方法已经生成，但轨迹没有展示它影响后续研究。不能把这种情况直接说成实现失效。

判定分三个问题：动作有没有实现；检查是否证实；研究指标是否改善。三者分别记录，不用 AUC/NDCG 增减替代方法验收。下文的“符合”限于本次已观察行为，不表示所有任务、所有负例都已测试。

## 28 个实例逐项判断

| 实例 | 应完成的行为 | 六条轨迹中的实际行为 | 判断 |
| --- | --- | --- | --- |
| open | 保留任务硬约束，允许 Agent 在范围内研究 | TIGER/HSTU/WuKong/RankMixer/OneTrans 的 ScopeSpec 保留配置约束。HSTU 后续诊断却把可选配置提示称为限定空间；问题出在下游解释，非 scope 输出丢约束 | scope 动作符合；开放探索的下游理解有偏差 |
| constrained | 有明确约束并传给下游 | IntSR 保留固定候选集、推荐/搜索分别评测及等权宏平均要求；计划和正式结果保持该协议 | 动作符合 |
| paper_retrieval | 将给定论文资料及来源交给研究方法 | IntSR 每轮读取 3 张论文卡片，文件哈希匹配，规划器实际输入包含这些来源；HSTU/WuKong/OneTrans 两轮均 sources=[] | IntSR 符合本地资料读取；其他三项未触发。尚未证明论文改变决策 |
| task_diagnostics | 基于当前父实验和源码诊断，区分事实、解释和缺失证据 | 六任务均有事实与解释；HSTU 第二轮同时拿到 3-block champion 的指标和 parent_settings，却又说没有 3-block 测量。部分诊断把 optional hints 解释成硬限制 | 部分符合，存在事实遗漏与约束误读 |
| historical_experience | 返回适用历史记忆供后续使用 | HSTU/WuKong/OneTrans 第二轮各收到首轮 1 条，RankMixer 收到 3 条；提议或选择理由有首轮引用。首轮无历史时返回空符合职责 | 动作符合；本次验证的是同次运行跨轮消费 |
| evidence_reasoning | 从证据形成可证伪的提议、控制和验证方式 | TIGER 两轮提出解码行为改动；HSTU 提出 4→3、3→2 blocks，后者引用首轮测量与记忆。不是程序直接替 LLM 指定本轮动作 | 基本符合；HSTU 研究范围受诊断提示影响，且只是配置级改动 |
| explicit_search | 构建有界候选空间，产生不同可执行假设 | WuKong/RankMixer 每轮缓存 4 案，按固定随机种子和规则取 2 案；IntSR 每轮缓存 2 案、交付 1 案。不是四个方案都做实验，也不是穷举寻优 | 符合当前有界搜索实现；IntSR 的下游选择退化为单案判断 |
| learned_generation | 用已学模型引导候选，并生成新方案 | OneTrans 首轮为显式 cold_start；第二轮策略给两个种子打分，选择较高者，再由 LLM 加入 sparse clip 改动，产生新 action | 第二轮动作符合；首轮只验证冷启动，未验证学习效果优于无模型生成 |
| model_estimate | 结合目标、证据、成本、风险与不确定性选择候选 | RankMixer 真正比较两个方案，并引用第一轮负结果调整理由；TIGER/HSTU/IntSR/OneTrans 每轮只有 1 案交给选择器，主要做可行性与风险分析 | RankMixer 展示比较行为；其余仅覆盖单案判断。不能把全部调用算成多案选择验收 |
| probe_screening | 在正式计划交付前，对同批候选做等预算独立短试验并择优 | WuKong 4 个独立 probe 都实际训练 20 更新、正式选择前评分；每轮选择本批较高 AUC，交付一案 | 动作符合；20 步尚不足以识别 early-stop-patience 的长期作用 |
| feature_plan | 规划特征构造/变换，说明允许的数据来源、训练推理一致性及特征入模 | IntSR 两轮都规划评分头结构，并明确保持原 candidate feature construction / encoded inputs 不变 | **动作偏离**：模型结构改造被作为特征方法执行 |
| model_plan | 规划模型结构与维度、前向/梯度参与、保存加载验证 | HSTU 规划 block 数改变及对应检查；实际 model.json、训练回执与候选结构对应。首轮训练后观察出错属于后续验证未完成 | 规划动作符合；只验证了已有模型深度配置场景 |
| training_plan | 将训练改动、执行预算和检查交付给执行器 | WuKong/RankMixer/OneTrans 的参数与预算真实执行；RankMixer 第二轮 warmup 设计与“首步等于基础 lr”的判据不协调 | 参数交接符合；RankMixer 的验证计划部分偏离 |
| intent_verification | 用执行证据验证改动意图，不能只看文件变化 | HSTU 两轮都运行 CPU 入口/结构对照，确认请求 3/2 blocks、对应 block groups 与输出形状 | 本次两轮动作符合。其他任务 default 触发的意图观察另有错误，见任务分节 |
| mechanism_verification | 训练后核验机制真正进入模型或优化过程 | HSTU 首轮额度耗尽，未完成独立 checkpoint 确认；第二轮训练后确认 2 blocks、梯度/消融及 round trip，另确认父 checkpoint 3 blocks | 部分符合；第二轮补到的证据不能改写首轮 error |
| fixed_protocol | 按固定协议评分，保留可比较正式测量 | 12 份正式候选的 evaluate 输出、result.metrics 和父协议一致；OneTrans 使用固定前 204800 验证样本，TIGER 使用固定 checkpoint 解码 | 本次评分与交接符合；此次审查没有重新训练或重算全部预测 |
| effect_analysis | 从实测候选、父结果计算效果 | 12 轮 metric_delta 均核对为候选分数减对应父实验分数；RankMixer 第二轮父实验仍为 baseline，未误用较差首轮 | 动作符合 |
| segment_diagnostics | 按指定分群分别比较候选与父结果 | TIGER 的 short/long 两组覆盖全部 22363 用户，分组分数进入假设分析；没有自动生成研究相关的新分群 | 符合固定分群职责，未覆盖自适应分群；definition_id 残留 HSTU 命名 |
| hypothesis_analysis | 区分效果、机制和不确定性，将结果与假设关联 | 正向/负向效果均有对应解释；WuKong 区分 probe 与 formal，IntSR 区分 rec/search，HSTU 标出微小收益与机制未确认，OneTrans 区分参数生效与收益失败 | 关键行为基本符合；单次收益没有证明因果解释 |
| result_feedback | 选取真实结果及其来源作为反馈 | 六任务两轮反馈中的指标与正式 result 一致，并含假设解释、来源与协议 | 动作符合 |
| process_feedback | 记录执行过程与失败，支持后续纠错 | 取步骤终态及 attempt 记录；普通任务每轮 11 条，WuKong 21 条。这些记录均为 success/measured，辅助 checker error 不作为独立 process 条目；错误仍保留在共享 result 内 | 符合当前步骤摘录实现，但过程反馈粒度偏粗 |
| facts_only | 无 LLM 因果推断，保存测量事实 | RankMixer 两轮保留状态、协议、指标，和原结果相同；checks_passed=true 表示基础检查，不包含动态观察全通过 | 动作符合；事实快照缺细分观察状态，单独阅读容易误解 |
| reflective_summary | 分开事实、解释、条件、建议；不把 checker 错误总结成算法失败 | 多数反思做到上述区分；RankMixer 第二轮建议“在冻结判据下改为按峰值打分”，混淆原判据与未来更合理判据。OneTrans 的 fact 写候选 intent passed，同时后文说明 parent unavailable，聚合状态不够直白 | 部分符合，不能把所有反思记为无语义问题 |
| reusable_methods | 从证据产出有前提、步骤、反例和验证的可复用方法 | RankMixer 两轮都有完整结构；首轮验证“先查真实 optimizer 参数”方法，并在下一轮知识中返回。第二轮 peak 替代 first-step 的方案只能作为新检查契约，不能重新认证旧轮 | 产出基本符合；第二轮需保留冻结判据边界，跨场景迁移未验证 |
| context_memory | 持久化事实与经验并供研究上下文使用 | 12 轮输出的 memory IDs 均在 memories 表中；选择 historical_experience 的四任务确有第二轮检索和引用 | 动作符合；只验证本次跨轮记忆，不等于跨任务迁移 |
| selection_statistics | 用实测反馈更新动作收益/失败统计 | WuKong 两轮写入 2 份正式结果，收益数值正确；当前显式读取 action_statistics 的选择器是 model_estimate，WuKong 选用 probe_screening | 更新动作符合；这条配置没有展示统计影响下一轮选择 |
| research_tools | 根据证据更新可消费研究规则/工具能力 | OneTrans 首轮正收益不产生规则；第二轮负收益写入 1 条 deprioritize 规则。当前实现是规则文件，不生成任意工具代码；没有第三轮消费 | 已产出，未验证非空规则消费。规则匹配仍依赖 change_object 完整文本相等 |
| research_model | 用实测研究记录更新提议价值模型，并明确验证/启用状态 | OneTrans 使用本轮记录拟合 66 维特征的线性收益模型；首轮 1 条样本，第二轮实际加载；最终 2 条样本，promoted=false | 在线更新与消费动作符合；没有独立验证，也未证明预测准确 |

## TIGER

主要动作符合解码研究流程：第一轮改变 code 去重发射，第二轮改变 code 内代表物品选择；源码、固定 checkpoint、排名变化和正式指标都有对应证据。7 项冻结观察分别由 3 个动态检查和 4 个任务级前置检查落实，不能只看 research_checks 目录。

诊断仍有越界推理。第二轮从 NDCG@10 / Recall@10 约 0.51 推断主要损失在排序；这个比值反映命中样本的位置折扣，单靠该值不能判定候选召回损失与排序损失谁占主导。同一诊断又承认缺少 beam 候选池 recall ceiling。该结论应作为待验证假设，不是确定的瓶颈事实。

分群实例完成的是固定历史长度分组；`definition_id=hstu-fixed-segments-v1` 是命名残留，不能描述成它自主设计了符合新研究目标的分群。研究质量和动作真实性的证据见 [TIGER 报告](tiger.md)。

证据键：`method:002:retrieve_knowledge:task_diagnostics`；两轮 `method:<round>:analyze_result:segment_diagnostics`；`rounds/001|002/artifacts/decoding_preflight.json`。

## HSTU

`model_plan`、`intent_verification` 的核心动作确实落实：计划改变深度，Agent 改 model.json，训练和检查观察对应结构。首轮 `mechanism_verification` 没完成；第二轮完成，不能将两轮合并后声称各轮机制检查均通过。

发现更上游的问题：第二轮诊断的输入已含 `parent_settings.num_blocks=3` 和 `experiment:exp-001:validation` 的 0.06577805837225091，输出的 missing_evidence 却说没有 3-block 测量。这是已知事实没有被诊断正确消费。

输入还明确标记 `preset_role=optional_hints_not_source_research_limits`，诊断/提议却反复称“sanctioned depth space”“remaining sanctioned adjacent depth”。选择 2/3 blocks 本身合理，但把提示当边界不符合开放探索要求。范围偏窄不能归因于 `open` 实例写死了候选。

证据键：`method:002:retrieve_knowledge:task_diagnostics` 中 sources 的 task source-facts 与 diagnostics.agent_task_diagnosis；两轮 proposal/plan/result 见 [HSTU 报告](hstu.md)。

## WuKong

`explicit_search`、`probe_screening` 的动作最明确：每轮先生成 4 个候选空间，程序按种子取 2 个，分别训练 20 更新；选择实测较高者，再跑正式预算。两轮选择均与本批 probe AUC 排序一致。

第二轮 patience=6 的 probe AUC 为 0.9045151808273312，与第一轮 lr=0.002 的短试验相同。20 更新时早停尚未发生，所以这次选择验证的是短训可运行性与相对于另一个 batch-size 方案的短期分数，没有验证 patience 的预期机制。正式训练后 AUC 增加，同时更新数从 670 到 1072；反思正确保留了这种预算/过程差异，没有把 probe 结果当正式收益。

`selection_statistics` 写入两次正式收益 0.0006670466104359285、0.0005006676220639106，但 `probe_screening` 不读 action_statistics。这一配置验证了统计写入，没有验证统计驱动研究。

证据：`search_space:<round>:explicit_search`，`result:probe-*`，两轮 `policies/exp-00*/selection_statistics.json`。消费入口见 [ModelEstimateSelector](../../../src/openrse/proposal/methods.py#L409)，写入见 [SelectionStatisticsUpdater](../../../src/openrse/evolution/methods.py#L213)。

## RankMixer

模型选择与经验使用有实质效果：首轮比较梯度裁剪和减小 lr_dense，选择后者；负结果写入记忆。第二轮引用 memory-exp-001，认为 400 步内原 StepLR 不触发，转向 per-step warmup/cosine。它没有简单重复首轮失败方案。

问题在观察设计和反思边界：冻结意图判据要求 dense lr 首步 0.001、embedding lr 首步 0.01，并随后 warmup 上升；实现的常规 warmup 首步分别是 0.00005、0.0005。训练和优化器参数真实变化，但该实现不满足原文字判据。

第二轮 reflective_summary 建议“under the frozen criterion”按 peak 和 last-step 计分；reusable_methods 也建议“Score against the peak, not against the first step”。这是更合理的后续检查设计，却改变了原判据含义。应发布新计划/检查版本，旧观察继续保持 error，不能靠反思将其补成通过。

`facts_only` 和 `process_feedback` 保留的是基础状态/步骤状态；两项动态 error 主要藏在 result 的嵌套证据里。这解释了为什么看粗粒度面板容易以为全部检查成功。

证据：`rounds/002/plan.json`；`method:002:distill_experience:reflective_summary`；`method:002:distill_experience:reusable_methods`；实际 optimizer 首步在 `rounds/002/artifacts/training.json`。

## IntSR

**这是最明确的实例语义偏离。** `FeaturePlanBuilder` 的要求是允许训练输入上的特征、推理 schema 一致及特征入模；第一轮计划却写“replace the shared candidate-scoring MLP with two task-specific ... heads”，并要求“Preserve ... candidate feature construction”。第二轮再加共享 scorer residual，仍保持 encoded inputs 不变。两轮都属于模型评分结构研究，不是本任务想覆盖的特征构造/变换实例。

偏离贯穿生成和规划：explicit_search 收到了 `planning_method=feature_plan`，但候选池仍含评分头/损失改动；程序抽出一个后，model_estimate 只有一案可选，feature_plan 又沿该案生成模型计划。当前 PlanDetails 检查参数、观察绑定和输出结构，没有检查 `planning_domain=feature` 是否对应特征动作。仅把 YAML 改成 model_plan 会使这条轨迹名字更准确，却不会完成 feature_plan 的验证目标。

第二轮还有独立的计划矛盾：要求共享分支最终投影和 bias 零初始化，又要求训练前将该分支清零必须改变分数。零初始化时贡献已经是零。应在训练前验证结构、路由或可学习性，把训练后非零贡献/消融效果交给机制检查；不能要求初始化状态证明训练后的参与效果。

论文卡片确实读入并进入规划输入，三份文件 SHA-256 与原回执一致。没有直接证据表明某篇资料推动了选定动作，因此 paper_retrieval 可记为资料交付通过，论文驱动研究仍待验证。

证据：两轮 `execution_plan:exp-00*` 和 `search_space:<round>:explicit_search`；`method_input:<method:00*:build_plan:feature_plan.input_sha256>`；[scoped_plan](../../../src/openrse/proposal/methods.py#L620)、[BuildPlanStep](../../../src/openrse/proposal/steps.py#L56)。

## OneTrans

学习链路有真实动作：首轮正式结果训练 bootstrap；第二轮价值模型对两个种子分别预测收益 0.03335403501239166（sparse-lr=0.2）和 0.03146126504805589（bimask_soft），选择前者，再由 LLM 加入 grad-clip-sparse=90。最终 proposal 的 action 与 seed 不同，训练实际消费了参数。

这说明模型打分参与了生成；不说明它预测得好。只有一条训练样本时，两个种子都被预测为正收益，而新方案的正式 AUC 实际下降 0.03813011723451898。新方案还额外改变了 clip，不能把 seed 的预测值当作对最终组合的精确预测。当前研究模型是小型提议收益模型，不是底层 LLM 训练。

意图检查的候选分支实测 Adagrad lr=0.2、RMSprop lr=0.002、clip=90，返回 passed；父对照没有相应 override，脚本返回 unavailable。按“候选满足而父方案不满足该变更”的比较要求，父方案缺参数应被识别为有证据的反例，而不是自动变成不可测。原聚合观察仍是 unavailable；训练后机制检查独立通过。

research_tools 首轮无规则合理，第二轮负收益产生降优先级规则也符合当前实现。但规则尚未被后续轮读取；其精确 change_object 文本匹配能否命中新生成的近义提议也未测试。

证据：events 的 policy_cold_start / policy_inference / policy_generation；`policies/exp-001/bootstrap.json`；`rounds/002/research_checks/intent/candidate_consumes_sparse_launcher_overrides/receipt.json`；`policies/exp-002/research_tools.json`。

## 应优化的通用能力

| 顺序 | 修正点 | 验收方式 |
| --- | --- | --- |
| 1 | 实例意图贯穿提议生成、选择和规划；补充领域动作要求，识别 feature/model/training 错配 | feature_plan 收到纯模型改造时应返回有界纠正；正确特征方案需说明变换、可用输入、训练/推理一致性和入模证据。不能用换 YAML 名称代替验证 |
| 2 | 已测事实优先与提示性质一致：区分 sealed measurement、实际执行参数、源码默认值、可选配置示例 | HSTU 3-block 父实验已测时不再说“未测”；optional hints 不被提升成硬约束；诊断中的缺证据条目可与事实索引交叉核对 |
| 3 | 冻结前核对阶段、初始化与判据的一致性；修复参数实验父对照 | 覆盖零初始化 residual、warmup 首步/峰值、父方案缺 override 三类正负例。保留有界修正；已有训练结果与错误证据继续进入反馈 |
| 4 | 反馈输出明确区分基础检查、观察整体状态、候选子记录与对照子记录；反思不得重解释旧冻结判据为已通过 | process_feedback/facts_only 可直接看见 error/unavailable；RankMixer 的新峰值判据作为新版本建议，不能替旧实验“补通过” |
| 5 | 单独验证能力更新的后续消费，而非仅检查文件存在 | 统计确实进入后续候选机会/选择决策；非空规则在匹配与不匹配案例中表现正确；研究模型排序和变异有受控行为对照。真实指标收益另行评价 |

这些修正应落在公共研究输入、方法契约、观察执行和反馈模块。无需给六个任务各写新的研究分支，也不需要改动 13 步 workflow。此文只记录审查结果，尚未实施上述代码优化。

## 本次只读复核

- 逐轮核对 12 份 ScopeSpec 与任务约束；选择的 proposal ID 均来自本轮候选。
- 12 份 evaluate 输出与 result.metrics 一致；父/候选 protocol_id 一致；effect_analysis 差值与对应父分数一致。
- 12 份 result_feedback 指标与结果一致；apply_update 返回的 memory IDs 均实际持久化。
- 四项选择 historical_experience 的任务，第二轮返回记录确实来自 exp-001。
- IntSR 三张论文卡片哈希匹配，两轮规划方法的保存输入包含这些资料。
- 用保存的 OneTrans bootstrap 重新计算两个种子分数，与 policy_generation 记录的选中父提议与分数一致。仅本地数值读取/计算，无模型 API 调用。

源码用于解释当前实现边界；各条运行行为判断以保存的输入、输出、计划和回执为依据。运行版本信息沿用 [evidence.json](evidence.json)。
