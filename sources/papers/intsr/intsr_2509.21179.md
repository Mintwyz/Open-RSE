# IntSR：查询驱动的搜索与推荐联合建模

论文：IntSR: An Integrated Generative Framework for Search and Recommendation。
作者：Huimin Yan, Longfei Xu, Junjie Sun, Ni Ou, Wei Luo, Xing Tan, Ran Cheng, Kaikui Liu, Xiangxiang Chu。
版本：2025-09-25，arXiv:2509.21179v1；本卡片按该版本核对，非论文全文。
原文：[方法与实验](https://arxiv.org/html/2509.21179v1)，[PDF](https://arxiv.org/pdf/2509.21179v1)。

## 论文依据

第 3.1–3.3 节用不同查询模态统一搜索、推荐和排序；QDB 分开处理历史与查询位置，结合因果、session-wise 和 invalid-Q 掩码。第 3.4 节通过 DSFNet 融合场景。第 4.4 节、表 4 比较查询、掩码、相对偏置与场景模块的消融。原文结果属于原论文实验，不是 OpenRSE 已测收益。

## 当前任务可检验的假设

本地入口为 `models/IntSR.py`、`models/intsr_layers.py`；启动器使用冻结 Qwen 查询特征。可研究查询投影、特征尺度或场景融合是否更好保留两任务信号。先核对当前实现与输入，再由 Agent 选择方向，不限定为这些示例。

计划应给出训练与推理一致的变换，并通过合成输入核对其参与前向。收益由推荐、搜索两项固定 NDCG@10 及其等权均值测量；本卡片没有实测结论。

## 输入与协议条件

保留预测时可用的信息、既有 session 掩码、冻结特征和每条请求的 100 个候选身份与顺序。第 3.5 节的时间对齐负采样还需要可核实的物品可用时间，不能凭数据中没有的时间字段直接照搬。论文中的召回与线上指标不替代当前固定候选排序协议。

资料核对：2026-11-26。检索线索来自 FrontierScholar 快照 `v20261023-fr20261022-7af62291-ix1.2`，机制以所链原文为准。
