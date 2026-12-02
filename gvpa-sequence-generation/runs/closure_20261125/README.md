# GV02-01 结项补强实验

2026-11-25 的独立训练稳定性、预训练消融与候选筛选结果。本目录保留训练产物和协议；**汇报与候选交付使用 `final_analysis/`**。

## 入口

- `final_analysis/closure_report.md`：完整结果。
- `final_analysis/training_seed_results.csv`：20 个生成集（每组 100 条），包括 9 个主模型 run、3 个阶段删除消融、6 个预算匹配对照，以及两个历史统计 baseline。
- `final_analysis/training_seed_summary.csv`：三个训练 seed 的均值与样本标准差。
- `final_analysis/matched_budget_data_ablation.csv`：固定训练更新预算的辅助数据对照。
- `final_analysis/per_sequence_joint_screen.csv`：全部 2000 条输出的交叉评价。
- `final_analysis/deduplicated_candidates.fasta`：156 条主模型初筛候选。
- `final_analysis/coverage_reviewed_candidates.fasta`：139 条额外通过训练集 core 覆盖复核的候选。
- `final_analysis/coverage_reviewed_representatives.csv`、同名 `.fasta`：10 条复核代表。
- `final_analysis/failure_cases.csv`、同名 `.fasta`：19 条失败例。
- `final_analysis/validation_results.json`：输入、checkpoint、训练预算、筛选计数与 CSV/FASTA 一致性核验。

`analysis/` 保留首次未做预算匹配与 core 复核时的分析过程，其结果不可与 `final_analysis/` 拼成额外独立模型。

## 图表

| 图 | 内容 |
|---|---|
| `final_analysis/figures/01_training_seed_stability.png` | 三个独立训练 seed；柱为均值，误差线为样本标准差，点为每次结果 |
| `final_analysis/figures/02_matched_budget_pretraining_ablation.png` | 辅助+蓝藻 vs 仅蓝藻，匹配更新预算的三个配对 seed |
| `final_analysis/figures/03_joint_screen_retention.png` | 固定分母的逐步保留率；最后 core 覆盖一步标记为探索性复核 |
| `final_analysis/figures/04_profile_and_embedding_cases.png` | Profile 与嵌入距离的关系；高 profile 不能替代分布检查 |
| `final_analysis/figures/05_representative_alignments.png` | 三个模型各一条复核代表与最近真实序列的比对 |

## 复现

从 `gvpa-sequence-generation/` 执行。建议使用独立环境，安装主 `requirements.txt`；`numba` 是精确比对加速可选项，不安装则使用相同 Python 实现但运行更慢。

本轮验证环境为 Python 3.12.12、PyTorch 2.8.0、NumPy 2.2.6、Transformers 4.57.0、Numba 0.68.1、Matplotlib 3.10.7、scikit-learn 1.7.2、HMMER 3.4、MAFFT 7.526。ESM-2 权重沿用缓存的 `facebook/esm2_t6_8M_UR50D`。HMMER/MAFFT 属于系统工具，需要可执行文件及动态库可用。

```bash
python experiments/run_closure_training.py --device cuda
python experiments/run_closure_budget_control.py --device cuda
python evaluation/analyze_closure.py \
  --hmmsearch /path/to/hmmsearch \
  --mafft /path/to/mafft \
  --device cuda \
  --include-budget-control \
  --output-dir runs/closure_20261125/final_analysis
python evaluation/plot_closure_results.py
python evaluation/validate_closure.py
```

已有训练阶段仅在命令、源代码哈希、输入和 checkpoint 哈希相符时复用。跨环境或修改训练代码重跑时，使用训练入口的 `--output-dir` 和预算对照的 `--suite` 选择全新目录；分析入口的 `--suite` 同步修改。绘图入口使用 `--analysis` 指向对应结果。`validate_closure.py` 是本次交付的固定目录核验器。

训练 seed=42/7/123，每个 checkpoint 的生成 seed=42，主表不把它们与历史三个采样 seed 混合。旧 VAE checkpoint 选取规则不同，因此本轮三个主模型均重新训练，10 月数字保留为历史结果。

## 筛选口径

原始生成数始终为 100；不先过滤后补采样。联合条件为合法字符、长度 59–91 aa、PF00741 E≤1e-3、相对于全部 165 条真实序列无高覆盖近重复、ESM-2 最近训练距离≤0.14885225892066956；另报告疏水 run≤7 和精确去重。

严格新颖性沿用最终整合器的 +2/-1/-2 比对与 coverage≥0.8；历史训练集新颖性和批内多样性沿用 +1/-1/-1。Numba 版本与原始两套实现逐对核验，不能直接混用两种新颖率。

core profile 只用 139 条 train 单独比对构建。core 双边覆盖≥80% 是发现片段重排后的额外探索性审查；它也会筛掉 9 条较长真实序列，因此未通过不等于生物学无效。旧 ESM-2 阈值使用真实 valid+test 校准，联合率是探索性筛选结果，不是新的独立测试性能。
