# OpenRSE 论文方法接入规范与当前 PR 修改清单

本文档面向参与 OpenRSE 论文机制接入的开发者，目标是以 OpenRSE 现有的 **3 模块（Proposal / Execution / Evolution）、13 步骤、28 项基础实例** 为统一底座，把各篇论文的核心机制拆解为可复用的标准积木，避免多人并行提 PR 时反复冲突与返工。

> 注：框架已完成三项底层扩展补齐——**自包含方法注册**（`capability` / `budget_group` / `method_configs` / `validator`）、**跨轮搜索与确定性晋升策略**（`SearchPolicy`）和**任务源码范围查询接口**（`adapter.editable_files()` / `source_layout()`）。公开仓库 `main` 分支已同步该更新，请所有 PR 直接基于最新 `main` rebase 并按本规范调整。

---

## 一、 论文唯一命名与合入顺序总表

为彻底避免文件名、方法前缀和 `scenario.task_id` 撞车（如 `RecRSI` 与 `Try Before You Evolve` 均曾缩写为 `recrsi`），统一约定各论文的唯一 `paper_slug`、方法前缀、配置名与合入顺序：

| 顺序 | 开发者 | PR | 论文名称 | 唯一 `paper_slug` | 建议配置文件名（HSTU 首验示例） | 建议 `scenario.task_id` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1（参考样板） | 王度 (`duwang-ustc`) | [#3](https://github.com/openrse/OpenRSE/pull/3) | RecRSI / DualEvolve | `recrsi` / `dualevolve` | `hstu_recrsi.yaml` / `hstu_dualevolve.yaml` | `hstu-recrsi` / `hstu-dualevolve` |
| 2 | 田睿 (`Ray-Tiann`) | [#2](https://github.com/openrse/OpenRSE/pull/2) | Try Before You Evolve / EvoRec | `tbye` / `evorec` | `hstu_tbye.yaml` / `hstu_evorec.yaml` | `hstu-tbye` / `hstu-evorec` |
| 3 | 业锦 (`wuhuo540`) | [#1](https://github.com/openrse/OpenRSE/pull/1) | RecHarness / VirtualMLE | `recharness` / `virtualmle` | `hstu_recharness.yaml` / `hstu_virtualmle.yaml` | `hstu-recharness` / `hstu-virtualmle` |
| 4 | 文亚 | 待提交 | Self-Evolving RecSys / Self-EvolveRec | `sers` / `self_evolverec` | `hstu_sers.yaml` / `hstu_self_evolverec.yaml` | `hstu-sers` / `hstu-self-evolverec` |

---

## 二、 论文接入的 4 条开发规范

### 1. PR 描述中需明确注明设计映射
提交 PR 时，请在 PR 描述中用简表注明以下信息：
* **命名**：注明 `paper_slug`、新增方法名、配置文件名与 `scenario.task_id`，确保与总表一致且无冲突。
* **13 步复用映射**：注明哪几步直接复用现有 28 项实例、哪几步新增原子实例、是否新增自定义 `SearchPolicy`。
* **核心文件改动说明**：注明是否涉及核心框架文件改动及原因。若现有扩展口确实装不下（如动态诊断反馈注入、参照探针 `reference_probe`），请在 PR 或 Issue 中明确标出缺口，由维护者统一评估补充抽象口，**禁止在论文 PR 内私自往核心控制流硬塞 `if config.my_paper:`**。

### 2. 代码归位与自包含注册
* **严格按三大模块归位**：新增方法必须放入 `src/openrse/proposal/methods/`、`src/openrse/execution/methods/` 或 `src/openrse/evolution/methods/`，在对应包的 `methods/__init__.py` 中注册导出；**禁止新建 `reproductions/` 等按论文名混放多阶段代码的目录**。
* **使用自包含注册接口**：在 `registry.register()` 中显式声明：
  * `capability="program" | "reason" | "code"`（凡调用 LLM 的方法必须声明 `"reason"` 或 `"code"`，自动接入 `direct_llm` / `mini_swe`）；
  * `budget_group="feedback"`（后评估阶段推理方法自动计入反馈预算预留）；
  * `config_type=<PydanticModel>` 与 `validator=<fn>`（方法专属参数统一放进 YAML 的 `method_configs:`，通过 `services.method_config()` 读取，**禁止往 `contracts.py` 的 `AppConfig` 顶层加论文专属字段**）。
* **禁止修改的全局核心文件**：论文 PR 原则上不得修改 `orchestrator.py`、`contracts.py`、`runtime/harnesses.py`、`runtime/budget.py` 及单个任务的 `tasks/<task>/`。
* **保留跨论文混搭能力**：校验器只检查真实的数据契约依赖，**禁止按论文名称写死互斥**（如禁止 A 论文与 B 论文同时配置）。

### 3. 跨轮搜索与确定性晋升走 `SearchPolicy`
* 凡涉及动态选择父模型、同轮组实验、延迟接受、回溯、最小增益门槛或提前终止的策略，一律实现并注册为 `SearchPolicy` 插件（通过 `registry.register_policy()` 与 YAML 中的 `search_policy:` 选择）。
* **强制边界规则**：确定性的分数结算、分支状态更新与冠军模型（`champion`）晋升**必须放在 `SearchPolicy.settle_trial()` 中执行**（位于可能报错/耗尽预算的 LLM 反思阶段之前），杜绝因反思 API 异常导致已测优胜模型无法晋升。

### 4. 解除单任务硬编码与交付配置规范
* **方法与任务解耦**：允许先在 HSTU 上做首验，但方法代码中**禁止出现 `scenario.adapter == "hstu"` 或硬编码 `train.py / model.py / model.json`**；源码范围与受保护文件统一通过 `services.adapter.editable_files()` 和 `services.adapter.source_layout()` 获取，目标数量等限制做成可配置参数。
* **公开配置标准**：
  * 示例 YAML 默认模型统一为 `openai/deepseek-v4.1-flash`（禁止提交个人私有/特定日期后缀模型名）；
  * 示例 YAML 放在工作台可扫描的目录（`configs/tasks/`，或待工作台统一支持 `configs/papers/` 后按统一路径存放）；
  * 新增任何本地知识文件或 prompt 资源，**必须同步登记到 `pyproject.toml` 的打包配置**，确保 `pip install` 安装后同样可用。

---

## 三、 PR 合入三层验收自检单（PR Checklist）

提交或更新 PR 时，请在 PR 描述中逐项勾选并附上输出证据：

- [ ] **门槛 1｜离线单元测试通过**
  - 新增针对本论文核心机制的单元测试，覆盖：**① 核心机制正向流转**、**② 失败/异常边界**（如反思失败不丢冠军、非法参数/未选方法配置被拦截）、**③ 所有 LLM 方法在 `direct_llm` 与 `mini_swe` 两种 harness 下均能通过解析与调用**。
  - 本地 `python scripts/verify.py` 与 `python -m pytest -q` 全绿（不破坏原有 28 项实例与 6 份内置任务配置）。
- [ ] **门槛 2｜配置与打包预检通过**
  - `openrse run --config <YAML> --plan` 与 `openrse doctor --config <YAML>` 均无报错。
  - 新增知识/资源文件已写入 `pyproject.toml`，干净 wheel 安装后可正常读取。
- [ ] **门槛 3｜真实闭环行为证据**
  - 提供至少 1 次**真实模型 API + 真实任务训练**（允许短预算/少轮次）的运行记录（标明命令、模型、轮次、基线与候选指标、成功/失败步数）。
  - 提供**机制生效的直接证据**（如技能被下游引用、规则更新触发下一轮策略变化、AST 改动校验生效等）；**不接受仅用假脚本 Agent + 全 0 分的烟测作为最终验收**。

---

## 四、 当前开发者 PR 问题追踪与修改清单

| 开发者 / PR | 状态与顺序 | 需要修改的具体问题 | 建议改法与验收要求 |
| :--- | :--- | :--- | :--- |
| **王度** (`duwang-ustc`)<br>[PR #3](https://github.com/openrse/OpenRSE/pull/3)<br>RecRSI + DualEvolve | **Request Changes**<br>第 1 个合入<br>（完成后作为团队参考样板） | 1. **非标准模型名与重名 `task_id`**：`hstu_dualevolve.yaml` 写了 `openai/gpt-5.6-luna`，`hstu_recrsi.yaml` 写了 `openai/deepseek-v4.1-flash-1017`；两份配置 `task_id` 均重名为 `hstu-beauty`。<br>2. **打包漏文件**：引用了 `configs/knowledge/dualevolve_hstu.md`，未加入 `pyproject.toml`。<br>3. **核心侵入与 HSTU 硬编码**：`DualEvolveLineage` 直接改了 45 行 `orchestrator.py` 与 `contracts.py`；`capabilities.py` 写死 `adapter == "hstu"`，`mechanism_space.py` 跨层引用内部 `PROTECTED` 且写死 `MAX_TARGETS = 2`。<br>4. **RecRSI 实测检查未全过**：自报实测中 `intent_verification` 耗尽预算、`mechanism_verification` 未通过对照判定。 | 1. 模型名统一改回 `openai/deepseek-v4.1-flash`，`task_id` 改为 `hstu-recrsi` / `hstu-dualevolve`。<br>2. 在 `pyproject.toml` 补齐 `configs/knowledge/*.md`。<br>3. 将 `DualEvolveLineage` 迁为 `SearchPolicy`，配置迁入 `method_configs`，删掉对 `orchestrator.py` / `contracts.py` / `harnesses.py` / `budget.py` 的直接修改；`mechanism_space.py` 改调 `adapter.editable_files()`，并将 `max_targets` 做成可配参数、解除 `hstu` 锁死。<br>4. 排查检查提示词/子预算后补跑一次完整 RecRSI 闭环并附结果。 |
| **田睿** (`Ray-Tiann`)<br>[PR #2](https://github.com/openrse/OpenRSE/pull/2)<br>Try Before You Evolve + EvoRec | **Request Changes**<br>第 2 个合入 | 1. **与 PR #3 命名撞车**：`Try Before You Evolve` 命名成了 `recrsi_*` 与 `configs/tasks/hstu_recrsi.yaml`，与王度的 RecRSI 冲突。<br>2. **目录结构违规**：新建 `src/openrse/reproductions/` 混放多阶段类。<br>3. **漏配 Harness 能力声明**：`recrsi_batch`、`evorec_research`、`evorec_periodic_skills` 未声明推理能力，切 `mini_swe` 直接报错。<br>4. **HSTU 硬编码**：直接读取写死的 `("train.py", "model.py", "model.json")`，记忆文案硬编码 `"HSTU"`，且校验锁死 `adapter == "hstu"`。<br>5. **底层改动耦合重**：`probe_select` 与 `reference_probe` 改动了 10 个核心/任务底层文件。<br>6. **验证不足**：无单元测试，仅有 96 用户 CPU + 假脚本 0 分烟测。 | 1. 将 `Try Before You Evolve` 统一改名为 `tbye_*` 与 `hstu_tbye.yaml`（`task_id: hstu-tbye`），**保留实现不删除**。<br>2. 删除 `reproductions/`，将两篇论文的方法按步骤拆回 `proposal/methods/`、`execution/methods/`、`evolution/methods/`。<br>3. 使用 `registry.register(..., capability="reason")` 自包含注册，补齐 `direct_llm` / `mini_swe` 切换测试。<br>4. 改用 `adapter.editable_files()` 读取源码，去掉 `"HSTU"` 硬编码。<br>5. **建议拆分或标明底层缺口**：EvoRec 可直接基于新接口独立合入；`Try Before You Evolve` 涉及的 `reference_probe` 与 `probe_select` 请先在 PR/Issue 中标明所需通用接口，对齐后再迁入（`min_gain` 已由框架原生支持）。<br>6. 补齐单元测试与至少 1 次真实模型 API 闭环验证（展示技能跨轮生效或短训筛选生效）。 |
| **业锦** (`wuhuo540`)<br>[PR #1](https://github.com/openrse/OpenRSE/pull/1)<br>RecHarness + VirtualMLE | **Request Changes**<br>第 3 个合入 | 1. **反思报错吞掉冠军模型的 Bug**：关闭了常规冠军更新，改在 `apply_update`（排在调 LLM 的反思之后）执行，一旦反思报错或预算耗尽，已测优胜候选无法晋升。<br>2. **直接改核心与硬互斥限制**：直接改了 `orchestrator.py` / `contracts.py` / `harnesses.py` / `budget.py`；`config.py` 写死论文必须成套选择且禁止 RecHarness 与 VirtualMLE 同时配置。<br>3. **交付入口与规划器不匹配**：配置放在 `configs/papers/` 导致工作台 UI 扫不到；默认启用了改结构的 `capacity/architecture` 方向却配了 `training_plan`。<br>4. **缺少测试与实测证据**：无单元测试，PR 中未附真实 API/GPU 实验记录。 | 1. 将 RecHarness 的组实验授权、组结果结算与结构跳跃延迟接受迁入 `SearchPolicy`（在 `settle_trial` 中确定性更新冠军，彻底解耦 LLM 反思失败风险），复用框架 `selected_formal_plan` 通道。<br>2. 配置迁入 `method_configs` 与 `registry.register(..., config_type=..., validator=...)`，清理对核心文件的直接改动；去掉按论文名互斥的硬校验。<br>3. 调整 YAML 路径（或与工作台扫描路径对齐）并使方向与 `model_plan` / `training_plan` 语义匹配。<br>4. 补齐单元测试（重点覆盖延迟接受与反思失败不丢冠军）及至少 1 轮真实运行记录。 |
| **文亚**<br>待提交<br>Self-Evolving RecSys + Self-EvolveRec | **待提交**<br>第 4 个合入 | **提前识别的框架对接点**：`Self-EvolveRec` 需要“更新诊断工具/指标，再验证新反馈是否影响模型改动”，而当前框架的 `apply_update` 尚无标准通路将动态诊断配置直接注入下一轮 `Execution.analyze_result`（当前 `segment_diagnostics` 为静态绑定）。 | 1. PR 描述中按规范注明 `sers` / `self_evolverec` 命名、13 步复用映射及所需核心扩展口。<br>2. 针对“动态诊断指标注入”先标出所需接口由主干统一补齐，**不要在论文 PR 里硬改 `execution/flow.py` 或 `tasks/`**。<br>3. 严格按三层验收门槛交付（含新诊断反馈影响下一轮模型改动的对照证据）。 |
