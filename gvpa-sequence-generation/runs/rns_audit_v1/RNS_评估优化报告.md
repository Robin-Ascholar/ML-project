# GvpA：RNS 与 ESM2 评价压力测试及优化

本报告由实际序列、实际 ESM2 推理和 PF00741 扫描生成，不含模拟嵌入或功能标签。

## 先看结论

RNS 可补充表示可靠性诊断，但不是全面优于最近训练序列距离的新指标。两者源自同一 ESM2 嵌入，不能称独立生物学验证。最终方案保留两条轴及其冲突，不用加权总分掩盖差异。

## 1. 方法与改动

- 文献依据：[Prabakaran & Bromberg, Nature Methods 2026](https://doi.org/10.1038/s41592-026-03028-7)。实现其随机近邻比例定义，而非调用作者软件；本实验是家族局部适配，不是原文全局实验的完整复现。
- 数据固定到 Git `968be848330b05ce9f993697de2f045577048287`，不切换或覆盖当前工作分支。
- 自然参照只使用 139 条 train；每条 train 独立打乱 1 或 5 次形成随机背景。主设置为自然:随机=1:1、k=10、背景 seed=17。另测 k=5/20 和背景 seed=29/43。
- 对照来自 valid/test 父序列，使用 3 个扰动种子；包括完全打乱、保守核心锁定后打乱、4 个保守位点突变、4 个可变位点突变。没有预设这些对照全部无功能。
- 保守性只按 train 残基计算，但复用冻结的全体 MAFFT 对齐坐标；存在对齐层面的转导信息，不能称严格从头盲测。
- 使用同一预训练 ESM2 的最后层残基均值，排除特殊与 padding token；余弦近邻，不将查询放入随机背景。排除精确自身及 train 父序列的整个派生背景族。
- 阈值仅用 13 条 valid 的经验 95% 分位数：RNS > 0.58、最近 train 余弦距离 > 0.016909 为告警。阈值相等不告警。
- 这些阈值没有分布无关或 conformal 覆盖保证；valid 很小，且历史项目曾用留出数据做分析，本次 test 只是协议固定后的评估，不是全新外部测试。
- 父序列 bootstrap 避免把三次扰动当成独立样本，但没有消除不同父序列之间的同源关联；区间不能解释为生物功能差异的显著性。
- 重算真实留出样本的实际告警率，不再把所有真实序列的离群标记强制置零。RNS 与距离分开解释，不输出单一功能分数、不自动丢弃候选。
- Profile 使用 PyHMMER，固定搜索空间 Z=100 和 E≤1e-3，并开启最大敏感度；与历史默认过滤器扫描略有不同，历史结果不被覆盖。

## 2. 真实序列、生成序列与压力对照

RNS 表示随机背景近邻占比；高分是表示/背景相似性告警，不是无功能概率。

| 组别 | n | Profile | 平均 RNS | RNS 告警 | 距离告警 | 双告警 | 仅距离、待解释 |
|---|---:|---:|---:|---:|---:|---:|---:|
| real_train | 139 | 100.0% | 0.004 | 0.0% | 0.0% | 0.0% | 0.0% |
| real_valid | 13 | 100.0% | 0.092 | 7.7% | 7.7% | 7.7% | 0.0% |
| real_test | 13 | 100.0% | 0.054 | 0.0% | 0.0% | 0.0% | 0.0% |
| LSTM / sample seed 42 | 100 | 98.0% | 0.035 | 4.0% | 3.0% | 1.0% | 2.0% |
| LSTM / sample seed 7 | 100 | 100.0% | 0.039 | 4.0% | 3.0% | 2.0% | 1.0% |
| LSTM / sample seed 123 | 100 | 99.0% | 0.046 | 3.0% | 5.0% | 3.0% | 2.0% |
| VAE / sample seed 42 | 100 | 97.0% | 0.553 | 55.0% | 57.0% | 51.0% | 6.0% |
| VAE / sample seed 7 | 100 | 97.0% | 0.526 | 53.0% | 59.0% | 50.0% | 9.0% |
| VAE / sample seed 123 | 100 | 96.0% | 0.535 | 52.0% | 62.0% | 48.0% | 14.0% |
| GAN / sample seed 42 | 100 | 100.0% | 0.716 | 68.0% | 81.0% | 68.0% | 13.0% |
| GAN / sample seed 7 | 100 | 100.0% | 0.817 | 81.0% | 86.0% | 81.0% | 5.0% |
| GAN / sample seed 123 | 100 | 100.0% | 0.763 | 76.0% | 83.0% | 76.0% | 7.0% |
| AA-frequency baseline | 100 | 0.0% | 0.924 | 93.0% | 91.0% | 87.0% | 4.0% |
| 3-mer baseline | 100 | 56.0% | 0.970 | 98.0% | 100.0% | 98.0% | 2.0% |
| control_shuffle / valid | 39 | 0.0% | 0.979 | 97.4% | 79.5% | 79.5% | 0.0% |
| control_core_preserved_shuffle / valid | 39 | 100.0% | 0.300 | 28.2% | 17.9% | 17.9% | 0.0% |
| control_mutate_conserved / valid | 39 | 100.0% | 0.228 | 20.5% | 17.9% | 17.9% | 0.0% |
| control_mutate_variable / valid | 39 | 100.0% | 0.069 | 7.7% | 2.6% | 2.6% | 0.0% |
| control_shuffle / test | 39 | 0.0% | 0.936 | 94.9% | 64.1% | 64.1% | 0.0% |
| control_core_preserved_shuffle / test | 39 | 100.0% | 0.436 | 38.5% | 23.1% | 23.1% | 0.0% |
| control_mutate_conserved / test | 39 | 100.0% | 0.413 | 41.0% | 20.5% | 20.5% | 0.0% |
| control_mutate_variable / test | 39 | 100.0% | 0.046 | 5.1% | 0.0% | 0.0% | 0.0% |

## 3. 测试集配对扰动的区分能力

高分方向均为更接近人工扰动；AUROC=0.5 为随机区分。区间按父序列重采样，而不是把同一父序列的三次扰动当作独立样本。每种对照仅 13 个测试父序列，区间仅为探索性区间。

| 对照 | 指标 | AUROC | 父序列 bootstrap 95% 区间 |
|---|---|---:|---|
| shuffle | rns | 0.995 | [0.982, 1.000] |
| shuffle | nearest_train_cosine | 1.000 | [1.000, 1.000] |
| shuffle | aa_composition_l1 | 0.500 | [0.500, 0.500] |
| shuffle | profile_failure | 1.000 | [1.000, 1.000] |
| core_preserved_shuffle | rns | 0.748 | [0.649, 0.848] |
| core_preserved_shuffle | nearest_train_cosine | 0.846 | [0.783, 0.933] |
| core_preserved_shuffle | aa_composition_l1 | 0.500 | [0.500, 0.500] |
| core_preserved_shuffle | profile_failure | 0.500 | [0.500, 0.500] |
| mutate_conserved | rns | 0.693 | [0.620, 0.775] |
| mutate_conserved | nearest_train_cosine | 0.844 | [0.787, 0.927] |
| mutate_conserved | aa_composition_l1 | 0.767 | [0.698, 0.901] |
| mutate_conserved | profile_failure | 0.500 | [0.500, 0.500] |
| mutate_variable | rns | 0.428 | [0.328, 0.513] |
| mutate_variable | nearest_train_cosine | 0.746 | [0.684, 0.858] |
| mutate_variable | aa_composition_l1 | 0.710 | [0.631, 0.823] |
| mutate_variable | profile_failure | 0.500 | [0.500, 0.500] |

### 在相同 valid-only 校准规则下的告警率

下表是人工扰动被检出的比例，不是失功能检出率。不能把较高检出率单独视作更好的生物学预测。

| 测试扰动 | RNS 告警 | 距离告警 |
|---|---:|---:|
| shuffle | 94.9% | 64.1% |
| core_preserved_shuffle | 38.5% | 23.1% |
| mutate_conserved | 41.0% | 20.5% |
| mutate_variable | 5.1% | 0.0% |

RNS 在部分固定阈值压力对照中告警更多，但其 AUROC 未超过距离；可变位点轻微扰动也不能被 RNS 稳定区分。这些结果应一起报告，不能只选有利数字。


## 4. 相同 4 个突变：位置敏感性

表中差值为保守位点突变减去可变位点突变；两组突变数量相同，但氨基酸组成变化并非严格匹配，因此不是纯结构因果实验。

| 指标 | test 父序列平均差值 | 父序列 bootstrap 95% 区间 |
|---|---:|---|
| rns | 0.36667 | [0.19487, 0.55385] |
| nearest_train_cosine | 0.00642 | [0.00301, 0.01031] |
| aa_composition_l1 | 0.01171 | [-0.00027, 0.02428] |
| profile_failure | 0.00000 | [0.00000, 0.00000] |

### 随机背景与 k 的敏感性

18 组配置中，三种深度模型按采样组平均的 RNS 顺序 LSTM < VAE < GAN 在 18/18 组成立。校准阈值却在 0.580–0.940 之间变化，不能跨背景比例直接沿用阈值。

## 5. 如何解释优化后的诊断

| 距离告警 | RNS 告警 | 解释边界 |
|---|---|---|
| 否 | 否 | 当前分辨率下无告警；不是功能通过。 |
| 是 | 否 | 离开训练近邻，但不接近本实验随机背景：待解释的新颖/偏移候选，不能自动判无效。 |
| 否 | 是 | 两种代理冲突，需要案例检查。 |
| 是 | 是 | 同时出现家族距离与随机背景相似性告警，优先人工复查。 |

### 具体案例

真实序列也可能触发告警；候选是否失功能需要额外验证。以下案例用于暴露代理之间的冲突，而不是发布淘汰名单。

| 类型 | 序列 | Profile | RNS | 最近 train 余弦距离 |
|---|---|---|---:|---:|
| known_real_rns_alert_not_a_rejection | `real::WP_015224598.1` | True | 0.70 | 0.02446 |
| profile_pass_but_both_alert | `LSTM / sample seed 7::lstm_temp1_seed7_0063` | True | 1.00 | 0.02400 |
| profile_pass_but_both_alert | `LSTM / sample seed 7::lstm_temp1_seed7_0067` | True | 1.00 | 0.03842 |
| profile_pass_but_both_alert | `LSTM / sample seed 123::lstm_temp1_seed123_0012` | True | 1.00 | 0.05518 |
| distance_only_do_not_call_nonfunctional | `VAE / sample seed 7::vae_empirical_scale0.75_temp0.6_seed7_0018` | True | 0.50 | 0.05561 |
| distance_only_do_not_call_nonfunctional | `VAE / sample seed 123::vae_empirical_scale0.75_temp0.6_seed123_0055` | True | 0.50 | 0.04582 |
| distance_only_do_not_call_nonfunctional | `VAE / sample seed 42::vae_empirical_scale0.75_temp0.6_seed42_0060` | True | 0.10 | 0.03942 |
| rns_only_proxy_conflict | `LSTM / sample seed 42::lstm_temp1_seed42_0027` | True | 1.00 | 0.01622 |
| rns_only_proxy_conflict | `VAE / sample seed 42::vae_empirical_scale0.75_temp0.6_seed42_0096` | True | 1.00 | 0.01606 |
| rns_only_proxy_conflict | `VAE / sample seed 7::vae_empirical_scale0.75_temp0.6_seed7_0020` | True | 1.00 | 0.01383 |

## 6. 结果文件

- `per_sequence_audit.csv`：逐条序列、RNS、距离、profile、对照位置及双轴诊断。
- `group_summary.csv`：组别汇总；`stress_test_auc.csv`：按 split 分开的配对评估。
- `sensitivity_summary.csv`：18 个 k/比例/背景种子配置，逐配置用 valid 校准。
- `mutation_position_pairs.csv`：同编辑数的位点对照。
- `case_studies.csv`：真实告警、profile/嵌入冲突、仅距离告警的可追溯案例。
- `records.csv`、`audit_sequences.fasta`、`training_conservation.csv`：完整输入和训练保守性。
- `embeddings.npz`：真实计算的嵌入缓存和序列哈希；`metadata.json`：源码、数据、模型与参数溯源。
- `figures/*.svg`：可缩放科学图，不依赖二维投影下结论。

## 7. 不能据此声称什么

不能声称真实功能、组装、折叠得到验证；不能把本地 GvpA 背景 RNS 当成论文的全蛋白空间分数；不能把 RNS=0 解读为充分学到了 GvpA 分布；也不能把同一模型的多个采样种子说成独立训练复测。
