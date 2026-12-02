# 选做实验 6 分类群条件生成结果

日期：2026-12-01。本实验检验向生成器提供来源条件后，能否改变生成序列的分类群相关残基模式。条件为 Nostocales 与 Oscillatoriales 两个目级分类群，不声称精确物种或真实功能控制。

## 先看结论

真实条件组的条件一致率为 67.3%，比无条件对照高 17.3 个百分点，三个训练 seed 的配对概率变化与真实 test 条件似然差均为正。结果支持有限的分类群可控性，不能宣称精确来源或功能已被控制。
Profile 通过率保持 99.3%，但严格新颖率 25.8% 没有超过无条件组的 27.3%；不能说所有质量维度均得到提升。

## 数据与对照

冻结数据不重划分。训练条件计数为 Nostocales 48、Oscillatoriales 15；valid 为 0/4，test 为 3/10。缺少可靠目级标注的序列不强行分配标签。共享初始化来自此前仅使用辅助及蓝藻 train 训练的家族 LSTM；条件微调只用 63 条有标签 train。
真实条件、每批打乱条件、无条件三个组均固定训练 100 epoch，使用相同初始化、采样数据流、学习率和生成参数。每组三个独立训练 seed；每个条件生成 100 条，采样 seed=42，两条件使用配对随机流。
全部输出强制长度 72 aa，排除长度捷径；该长度不是模型自主学到的结果。Checkpoint 固定使用最终 epoch，没有按生成效果或 test 选优。

## 外部序列判别器

判别器仅用真实 train 的氨基酸字符串拟合 2/3-mer TF-IDF 与逻辑回归，不看 FASTA header、生成器隐藏状态或生成样本。它与生成器分开训练，但仍是计算代理。
真实 test 的平衡准确率为 100.0%；混淆矩阵（真实×预测，顺序 Nostocales/Oscillatoriales）为 [[3, 0], [0, 10]]。test 只有 13 条，且在数据可行性检查时已查看该固定判别器结果，不能称全新盲测。

valid 缺少 Nostocales，未用它选择条件超参数。训练内四折检查可能存在同源序列关联，不能代替冻结 test 检查。

## 生成可控性和质量

各训练 seed 先对两个条件等权平均，再报告三个训练 seed 的均值±样本标准差。条件一致率是外部判别器与请求条件的一致比例，不能叫真实物种成功率。

| 组别 | 条件一致率 | PF00741 | 家族且条件一致 | 家族且条件且严格新颖 | 配对条件概率变化 |
|---|---:|---:|---:|---:|---:|
| conditional | 67.3% ± 6.2% | 99.3% ± 0.6% | 67.0% ± 6.5% | 16.3% ± 0.8% | 9.1% ± 2.9% |
| shuffled_condition | 50.2% ± 0.3% | 99.7% ± 0.6% | 50.0% ± 0.0% | 13.8% ± 1.8% | 0.1% ± 0.1% |
| unconditional | 50.0% ± 0.0% | 99.7% ± 0.6% | 49.8% ± 0.3% | 13.5% ± 2.0% | 0.0% ± 0.0% |

配对概率变化为 P(Oscillatoriales | 请求 Oscillatoriales) − P(Oscillatoriales | 请求 Nostocales)。同一模型、同一随机流、同一长度，正值表示条件沿期望方向改变序列特征。无条件组应完全相同，差值为零。

PF00741 采用固定搜索空间 Z=100、E≤1e-3。严格新颖性沿用主线全部 165 条真实序列与 NW +2/-1/-2、identity≥0.95 且双边 coverage≥0.8 的近重复定义。独立计算 profile、条件一致率、新颖性及其交集，避免仅凭分类分数判断成功。

## 真实留出序列的条件似然

固定真实 test 序列，分别提供真实条件与交换条件，比较每 token 的 NLL；正的“交换−真实”差值表示真实条件给出更高似然。先在两条件内分别平均，再取宏平均。

| 组别 | 宏平均 NLL 差值 | 由条件似然判断来源的宏准确率 |
|---|---:|---:|
| conditional | 0.01100 ± 0.00924 | 73.3% ± 14.5% |
| shuffled_condition | 0.00016 ± 0.00060 | 45.6% ± 31.2% |
| unconditional | 0.00000 ± 0.00000 | 50.0% ± 0.0% |

似然相同时按 0.5 计分，避免把无条件模型的平局误判为来源识别。NLL 与外部分类器是两种不同检查，但都不能证明生物功能。

## 分条件与候选交付

| 组别 / seed / 条件 | 条件一致 | Profile | 严格新颖 | 家族+条件+新颖 |
|---|---:|---:|---:|---:|
| conditional / 42 / Nostocales | 71% | 99% | 27% | 17% |
| conditional / 42 / Oscillatoriales | 56% | 99% | 25% | 14% |
| shuffled_condition / 42 / Nostocales | 50% | 99% | 28% | 12% |
| shuffled_condition / 42 / Oscillatoriales | 51% | 99% | 28% | 16% |
| unconditional / 42 / Nostocales | 49% | 99% | 28% | 11% |
| unconditional / 42 / Oscillatoriales | 51% | 99% | 28% | 16% |
| conditional / 7 / Nostocales | 70% | 100% | 25% | 18% |
| conditional / 7 / Oscillatoriales | 79% | 100% | 20% | 15% |
| shuffled_condition / 7 / Nostocales | 49% | 100% | 23% | 14% |
| shuffled_condition / 7 / Oscillatoriales | 51% | 100% | 23% | 10% |
| unconditional / 7 / Nostocales | 49% | 100% | 23% | 13% |
| unconditional / 7 / Oscillatoriales | 51% | 100% | 23% | 10% |
| conditional / 123 / Nostocales | 60% | 100% | 31% | 19% |
| conditional / 123 / Oscillatoriales | 68% | 98% | 27% | 15% |
| shuffled_condition / 123 / Nostocales | 50% | 100% | 32% | 17% |
| shuffled_condition / 123 / Oscillatoriales | 50% | 100% | 31% | 14% |
| unconditional / 123 / Nostocales | 50% | 100% | 31% | 17% |
| unconditional / 123 / Oscillatoriales | 50% | 100% | 31% | 14% |

真实条件组在条件内精确去重后，共 97 条同时通过 family、目标条件代理与严格新颖性检查的候选。不同条件的同序列若存在会分别保留标签，不能将此数解释为全局唯一序列数。

`illustrative_pairs.csv` 为每个训练 seed 按双条件 family/target 通过优先、概率变化降序选出的展示例；用于说明条件作用，不替代全部样本统计。

## 结项表述与限制

本实验对应选做 6 的来源条件探索，将物种条件适度放宽到有足够训练数据的目级分类群。是否支持可控性应联合阅读真实条件相对两个负对照、profile、新颖性与留出似然；不能把条件词写进 FASTA header 当作控制成功。
两个条件的数据数量不平衡、测试集很小、共享初始化已由历史验证集选择；本实验是探索性研究，不是物种归属或气囊功能验证。没有新增功能标签，没有训练功能预测器，也未自动完成选做 7。

完整代码、配置与输入哈希见上一层 protocol.json；生成模型及负对照 checkpoint、逐条评价、原始 FASTA 均保留。
