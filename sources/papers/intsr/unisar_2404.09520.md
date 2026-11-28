# UniSAR：区分搜索与推荐间的行为转移

论文：UniSAR: Modeling User Transition Behaviors between Search and Recommendation。
作者：Teng Shi, Zihua Si, Jun Xu, Xiao Zhang, Xiaoxue Zang, Kai Zheng, Dewei Leng, Yanan Niu, Yang Song。
版本：2024-04-15，arXiv:2404.09520v1；SIGIR 2024。
原文：[方法与实验](https://arxiv.org/html/2404.09520v1)，[出版记录](https://doi.org/10.1145/3626772.3657811)，[PDF](https://arxiv.org/pdf/2404.09520v1)。

## 论文依据

第 4.2 节区分推荐内、搜索内及两个跨场景方向的转移，以掩码提取、对比对齐和交叉注意力融合。第 4.1.2 节对齐查询与物品；第 5.3 节、表 5 分别移除转移、掩码、损失及融合，检查各部分的作用。原文包含 Kindle 实验，但分数不能直接当作本地基线。

## 当前任务可检验的假设

本地 `models/IntSR.py` 说明其使用 UniSAR 数据管线。可检查历史中的行为类型是否在特征转换和融合后仍被保留，以及查询与物品特征是否因尺度差异失衡。研究方向由实际源码与诊断决定，本卡片不要求新增四套编码器。

若提出转移感知特征，应先用历史类型和合成序列验证方向区分，再进行固定协议评分。需要对齐损失时，配对与负样本须来自允许的训练数据；本卡片没有本地实测结论。

## 输入与协议条件

先确认当前样本是否保留时间顺序、场景标识和合法配对，不能把重建的 Amazon 搜索行为等同于自然搜索日志。保留冻结查询特征与既有 session 掩码，不改变每请求 100 候选及顺序；分别报告搜索、推荐 NDCG@10 和等权均值。

资料核对：2026-11-26。检索线索来自 FrontierScholar 快照 `v20261023-fr20261022-7af62291-ix1.2`，机制以所链原文为准。
