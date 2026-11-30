# 从多样性评价到候选集合优化

这是已经实际运行的离散候选选择实验。与上一阶段的 RNS 审计相比，这次不仅“给每条序列打分”，还“在相同预算下选出一批互补候选”。

先看 [完整结果与严格解读](Soft_QD_候选集合优化报告.md)。

## 最重要的实测结果

固定从 870 条合格唯一候选中选 50 条：

| 指标 | 仅按质量排序（30 次并列打破均值） | 双参考 Soft-QD + RNS |
|---|---:|---:|
| 未参与优化的序列编辑多样性 | 0.1288 | 0.1626（相对 +26.3%） |
| 留出测试平滑覆盖分数 | 0.1773 | 0.2220（相对 +25.2%） |
| 平均计算质量代理 | 1.0000 | 0.9814 |
| 平均 RNS | 0.0000 | 0.0020 |

这是小幅牺牲质量代理换取覆盖和序列互补性的结果，不是全面最优。覆盖是连续核分数，0.2220 不表示“22.2% 通过率”；质量代理不是功能概率。原始训练参考方案的多样性只有 0.0968，双参考探索提高至 0.1626。

主集合含 23 条 LSTM、20 条 VAE、7 条 GAN 来源候选。即使 GAN 整体 RNS 偏高，仍有少数候选能为集合贡献互补性，不能按模型标签一刀切。

必须保留的负面结果：随机和纯多样性选择更分散；主双参考集合的编辑新颖比例为 42.0%，没有超过质量排序的约 44.9%；当前结果不能证明三目标全面提升。该新颖性是编辑距离口径，**不是 BLAST identity 口径**。

新增 36 项测试，加上原 RNS 33 项，共 69 项通过；包含选择预算/去重、贪心性质、精确编辑距离对照、来源哈希、FASTA 与逐序列清单一致性，以及新评分候选入口 smoke test。

## 方法边界

参考 [ICLR 2026 的 Soft Quality-Diversity Optimization](https://proceedings.iclr.cc/paper_files/paper/2026/hash/79eb0ed60c0660fc2fbe4a2bf75cf4cc-Abstract-Conference.html) 和[作者公开公式](https://soft-qd.github.io/)，迁移“质量加权的平滑最大覆盖”思想。

我们实现的是有限序列池的参考分布加权贪心选择，不是原论文 SQUAD 连续梯度优化的完整复现，也没有重训 LSTM/VAE/GAN。

实验分为两层，务必区分：

1. 原始适配：以自然训练序列作为覆盖参考。保留了其“更保守、编辑多样性可能下降”的结果，不包装成全面提升。
2. 后续探索：观察上述局限后，提出训练参考与可靠性加权候选参考各占一半的双参考目标。这个延伸是我们课程项目的适配思考，不冒充原论文方法或预注册盲测。

质量只是一项计算代理：profile 得分加 RNS 软权重。高分不等于真实可组装、功能好。RNS 不参与硬淘汰。

## 输入、预算和公平性

- 读取之前已完成的 [RNS 审计](../rns_audit_v1/README.md)，复用 320 维 ESM2 嵌入和逐序列扫描，不重复下载或推理。
- 来源固定为提交 `968be848330b05ce9f993697de2f045577048287` 中 LSTM/VAE/GAN 的 3 个采样种子，共 900 条生成记录；不是 3 次独立训练。
- 全池去重后 886 条，统一入口检查后 870 条。所有策略使用同一池，各选 50 条。
- 入口检查：标准氨基酸、训练长度范围 59–91、已有 PF00741 扫描通过、不是训练集完全复制。排除 16 条唯一序列，其中 13 条 profile 未通过、3 条训练复制。
- 训练集 139 条用于参考分布、带宽和 profile 归一化；valid/test 各 13 条只用于评估，不重新划分。此前研究过这些留出数据，不能宣称全新盲测。
- 主池加 3 个单采样种子池，共 4 个池；8 种方法（含双参考去掉 RNS 的消融）。随机选择与质量排序并列打破各重复 30 次，共 264 次选择。
- 原训练参考方案有 36 组敏感性配置；双参考延伸有 27 组。正式配置固定选 50 条、原带宽、RNS 下限 0.25、双参考比例 1:1，不按测试表现回选。

## 主要文件

| 文件 | 用途 |
|---|---|
| `Soft_QD_候选集合优化报告.md` | 结果、贡献、负面发现与边界 |
| `selected/all_seeds/soft_qd_reliable_pool.fasta` | 双参考探索方案选出的 50 条候选 |
| `selected/all_seeds/soft_qd_rns.fasta` | 保守的训练参考方案选出的 50 条候选 |
| `selected/` | 4 个池、全部 8 种方法的 FASTA；随机及质量并列选取保存种子 1000 的实例 |
| `selections.csv` | 全部 264 次选择的逐序列 ID、顺序、来源与边际增益 |
| `candidates.csv` / `excluded_candidates.csv` | 统一候选池、全部重复来源与排除理由 |
| `selection_metrics.csv` / `summary.csv` | 逐次指标与均值、2.5%–97.5% 分位范围 |
| `ablation_set_identity.csv` | 核查有/无 RNS 是否真的改变选择集合 |
| `sensitivity_metrics.csv` | 36 组原适配敏感性结果 |
| `dual_ref_sensitivity_metrics.csv` | 27 组双参考探索敏感性结果 |
| `*_selections.csv` | 每组敏感性配置的完整选择清单 |
| `design.json` / `exploratory_extension_design.json` | 原设计与明确标注的后续探索设计 |
| `metadata.json` | 输入、实现 SHA256、来源提交、冻结参数与耗时 |
| `evaluation_edit_distances.npz` | 精确序列编辑距离缓存；只用于评价，不用于选择 |

随机区间是随机子集分布，质量区间是同质量并列选取的分布，都不是生物学置信区间。FASTA 中的模型标签是来源成员关系；极少数相同序列来自多个模型，因此模型成员比例之和可能超过 100%。

## 图表

![固定预算对比](figures/01_fixed_budget_comparison.svg)

![质量与未优化的序列编辑多样性](figures/02_quality_sequence_diversity.svg)

质量、RNS、ESM2 覆盖不是互相独立的生物学证据。编辑距离未参与优化，但也不能替代 BLAST identity 或真实功能。

表格中的所有策略都按同一含 RNS 的质量代理及固定主评价口径计算。去掉 RNS 的方案只改变选择目标，不改变公共评价口径，因此其质量代理变低本身不是 RNS 有效的独立证据。另附同名 PNG 可直接放入 PPT。

## 完整实验复现

以下命令均在 `gvpa-sequence-generation/` 中运行。只需 NumPy，不需 PyHMMER、GPU 或在线访问模型。

```bash
python -m pip install -r requirements-soft-qd.txt

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python evaluation/optimize_soft_qd.py \
  --audit-dir runs/rns_audit_v1 \
  --output-dir runs/soft_qd_reproduction

PYTHONDONTWRITEBYTECODE=1 \
python -m unittest discover -s tests -p 'test_soft_qd.py' -v
```

已存在的非空输出目录默认拒绝写入。如明确重新运行本实验，可加 `--resume`；只重新生成约定名称的结果，编辑距离缓存必须通过输入与算法指纹校验才能复用。不会删除目录或修改原模型、FASTA、冻结拆分、RNS 审计。

当前工作区实际使用 `/home/simpleedu/miniconda3/envs/linearrag/bin/python`，NumPy 1.21.0。原流程约一分钟；额外耗时取决于电脑，距离缓存会加快复跑。浮点并列时，跨 NumPy/BLAS 版本可能出现等价候选的次序变化，不能据此宣称生物学差异。

## 给新的生成 FASTA 选一批候选

先用已有 `evaluation/score_rns.py` 对新 FASTA 评分，再运行新增选择入口。第一个步骤需要原 RNS 环境与模型权重；第二步只需 NumPy：

```bash
python evaluation/score_rns.py \
  --generated /path/to/new_generated.fasta \
  --audit-dir runs/rns_audit_v1 \
  --model-dir /path/to/esm2_t6_8M_UR50D \
  --output-dir runs/new_candidates_scored

python evaluation/select_soft_qd.py \
  --scores-dir runs/new_candidates_scored \
  --audit-dir runs/rns_audit_v1 \
  --reference-mode dual \
  --k 50 \
  --output-dir runs/new_candidates_selected
```

输出 `selected.fasta`、`selected.csv`、排除清单（如有）与参数/输入校验记录。`--reference-mode train` 可复现保守的训练参考目标；默认 `dual` 是明确标注的探索延伸。两者均复用冻结训练参照与带宽，不从新候选重新拟合阈值。双参考的候选参考项自然会随候选池变化，不能跨不同候选池直接比较该目标值。

合格唯一序列不足 k 时直接报错，不静默降低预算。通用入口使用之前的 13 条 valid 评分作过接口 smoke test，仅验证程序能运行；这不是新的生成实验或功能证据。
