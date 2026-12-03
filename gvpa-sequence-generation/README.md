# GvpA 序列数据清洗

本目录保存 GV02-01 项目的数据清洗代码与审计结果。原始课程 FASTA 保存在 `data/raw/course/GvpA.fasta`，清洗过程不会修改它。

分支整合与接口兼容说明见 [2026-12-03 合并记录](docs/integration_20261203/README.md)。历史结果保持冻结；新训练默认使用修复后的VAE，不能将旧结果重新解释为已使用修复版编码器。

最新补充：[2026-12-03 ProteInfer公开功能模型代理实验](runs/optional7_proteinfer_20261203/README.md)，是真实外部模型GO预测，不是课程指定GV01-02／GV01-03模型的严格复现。

[2026-12-02 选做6增强解码与选做7核查](../GV02-01_选做6改进与选做7核查_2026-12-02.md)，包含三训练seed、三采样seed、双序列判别器与负对照；运行说明见 [增强实验目录](runs/conditional_refinement_20261202/README.md)。此前选做7接入准备不计作完成实验，不使用Mock替代。

原始条件实验：[2026-12-01 选做6：分类群条件生成](../GV02-01_选做6_分类群条件生成_2026-12-01.md)，含1,800条原始输出及对照。这是目级来源条件探索，不是精确物种或功能控制。

## 新增：必做实验补强与评价闭环（2026-12-01）

以独立、冻结协议完成LSTM三臂、三个训练种子的训练量受控消融；修复VAE的27组采样对照；七个等原始预算候选池的统一选择；valid-only校准的RQ3、高维MMD与t-SNE；GAN过滤成本记录。

- [实测结论、完整产物与复现](runs/core_closure_v1/README.md)
- [完整证据报告](runs/core_closure_v1/必做实验补强与评价闭环报告.md)
- 统一评价7,265条查询记录，额外推理2,556条唯一ESM2序列；没有把历史复用、重复输出或采样种子冒充独立训练证据。
- 辅助预训练相对等训练量蓝藻对照提高合格且新颖产出；VAE仍有权衡，集合并非所有指标均改善。
- 本套实验保留固定Git源码与历史产物；2026-12-03已完成跨分支集成，不将不同协议的结果混为一组。

## 新增：VAE padding 修复与潜变量诊断（2026-12-01）

已修复编码器读取补齐后末状态的问题，默认按真实长度打包。保留旧编码作为单因素对照，实际完成 3 个训练种子 × 2 个编码方式 × 50 轮训练，评价 2,400 条序列，并分离潜变量与解码随机性的影响。

- [实测结果、潜变量结论与复现](runs/vae_padding_v1/README.md)
- [完整受控实验报告](runs/vae_padding_v1/VAE_padding修复与潜变量诊断报告.md)
- 历史结果和数据拆分未覆盖；新检查点只在 `runs/vae_padding_v1/`。
- 对照显示新颖性、多样性和复制率改善，但不是全部质量指标提高，不把非零 KL 或输出变化当作功能可控的证据。

## 新增：Soft-QD 候选集合优化（2026-11-30）

从事后评价升级为固定预算的集合选择：900 条已有生成记录统一去重和入口检查后，比较 8 种策略；完成原训练参考方案与后续双参考探索、消融、留出覆盖和未参与优化的序列编辑距离检查。

- [实际结果、输出 FASTA 与复现方法](runs/soft_qd_v1/README.md)
- [完整报告与严格局限](runs/soft_qd_v1/Soft_QD_候选集合优化报告.md)
- 全量对比：`evaluation/optimize_soft_qd.py`；新评分候选选择：`evaluation/select_soft_qd.py`。
- 仅依赖 NumPy，见 `requirements-soft-qd.txt`。这是有限候选池适配，不是完整 SQUAD 复现或功能验证；保留了训练参考方案多样性下降及 RNS 无额外选集收益的负面结果。

## 新增：RNS / ESM2 评价压力测试（2026-11-30）

已完成真实 ESM2 推理、PF00741 扫描、配对扰动、18 组敏感性配置及通用候选评分入口。

- [结果、结论与复现命令](runs/rns_audit_v1/README.md)
- [完整自动生成报告](runs/rns_audit_v1/RNS_评估优化报告.md)
- 全量实验：`evaluation/audit_rns.py`；新 FASTA 评分：`evaluation/score_rns.py`。
- 依赖单独列在 `requirements-rns.txt`，不改变原有训练环境要求。

RNS 是与距离互补的计算诊断，不是功能验证或自动淘汰规则。本次已在 RTX 4060 Laptop 上实际运行；下文早期 smoke test 的环境描述属于历史记录。

## 当前结论

- 原始记录：856 条
- 课程数据首次严格清洗：144 条
- NCBI/UniProt 覆盖审计及严格补充：157 条
- profile复核净救回：8 条
- 最终冻结 `dataset_v1`：165 条
- train / valid / test：139 / 13 / 13
- 跨集合最高identity：94.4%；达到或超过95%的跨集合序列对为0

冻结数据位于 `data/processed/dataset_v1`。模型必须使用其中已经固定的拆分文件，不得重新随机划分或直接修改；未来如需增删序列，应另建 `dataset_v2`。

完整的数据来源、过滤、HMM、MSA、划分和限制见 `data/processed/dataset_v1/dataset_report.md`；全部冻结文件的 SHA256 位于 `data/processed/dataset_v1/checksums.sha256`。

## 辅助预训练集

非蓝藻泛 GvpA 辅助集已单独冻结为 `data/processed/aux_pan_gvpa_v1`，不会改变蓝藻主数据集的任务定义和拆分：

- 高可信非蓝藻候选 655 条；排除与蓝藻 valid/test 达到 80% identity、双方 coverage 均不低于 80% 的 105 条；安全池 550 条。
- 550 条均通过 PF00741 gathering threshold，且均为非重复、标准氨基酸序列。
- 默认辅助预训练使用 `pretrain_95rep.fasta`（302 条 95% 去冗余代表）。
- 交给模型组的默认组合文件是 `pretrain_plus_blue_train.fasta`（302 条辅助代表 + 139 条蓝藻 train，共 441 条）。
- 预训练后只在 `blue_finetune_train.fasta` 上微调；验证和测试仍使用 `dataset_v1/valid.fasta` 与 `dataset_v1/test.fasta`。
- baseline 仍只使用蓝藻 `dataset_v1/train.fasta`；LSTM/VAE 同时报告“蓝藻从头训练”和“辅助预训练后蓝藻微调”，才能判断预训练是否有用。

具体文件含义见 `data/processed/aux_pan_gvpa_v1/dataset_report.md` 和 `training_recipe.md`，完整性校验见该目录的 `checksums.sha256`。该版本同样冻结；后续改动应另建 `aux_pan_gvpa_v2`。

## 严格清洗规则

序列必须同时满足：NCBI 当前分类属于蓝藻、注释明确为 GvpA、CDD 命中 `PRK09371 / CDD:181805`、明确标记为 full length（或 Protein feature 完整覆盖全长且无 partial 标记）、只含标准氨基酸、本地序列与 NCBI 当前序列一致、长度处于设定范围，并且不是 exact duplicate。

## 复跑命令

联网获取或复用 NCBI 缓存：

```bash
python preprocessing/strict_clean.py \
  --input data/raw/course/GvpA.fasta \
  --output-dir data/processed/strict_clean_v1 \
  --cache-dir data/interim/ncbi_efetch
```

仅使用已有缓存：

```bash
python preprocessing/strict_clean.py \
  --input data/raw/course/GvpA.fasta \
  --output-dir data/processed/strict_clean_v1 \
  --cache-dir data/interim/ncbi_efetch \
  --offline
```

安装 MMseqs2 后进行冗余聚类（输出目录应为空或使用一个新的目录名）：

```bash
bash preprocessing/run_mmseqs_clustering.sh \
  data/processed/strict_clean_v1/strict_included.fasta \
  data/processed/strict_clean_v1/clustering

python preprocessing/summarize_clusters.py \
  --metadata data/processed/strict_clean_v1/metadata_all.csv \
  --clusters-95 data/processed/strict_clean_v1/clustering/mmseqs_95_cluster.tsv \
  --clusters-90 data/processed/strict_clean_v1/clustering/mmseqs_90_cluster.tsv \
  --output-dir data/processed/strict_clean_v1/clustering
```

## 主要输出

- `data/processed/dataset_v1/all.fasta`：冻结的全部165条序列
- `data/processed/dataset_v1/train.fasta`：模型训练集
- `data/processed/dataset_v1/valid.fasta`：调参验证集
- `data/processed/dataset_v1/test.fasta`：最终测试集
- `data/processed/dataset_v1/metadata.csv`：身份、来源、profile、cluster和split信息
- `data/processed/dataset_v1/all.mafft.fasta`：真实MAFFT多序列比对
- `data/processed/dataset_v1/audit/`：清洗、补充、profile、MSA和泄漏审计
- `data/processed/dataset_v1/profiles/`：冻结时使用的官方与本地profile
- `data/processed/dataset_v1/checksums.sha256`：完整性校验

## 生成与评价最小流水线

当前已补充 9 月 9 日前需要的 baseline/evaluator  骨架。以下命令均在 `gvpa-sequence-generation/` 目录下运行。

生成 AA-frequency baseline：

```bash
python3 baseline/aa_frequency.py \
  --train data/processed/dataset_v1/train.fasta \
  --num-seqs 100 \
  --seed 42 \
  --output runs/baseline/aa_frequency_seed42.fasta
```

生成 k-mer baseline：

```bash
python3 baseline/kmer.py \
  --train data/processed/dataset_v1/train.fasta \
  --k 3 \
  --num-seqs 100 \
  --seed 42 \
  --output runs/baseline/kmer3_seed42.fasta
```

评价任意统一 FASTA 输出：

```bash
python3 evaluation/evaluate_all.py \
  --generated runs/baseline/kmer3_seed42.fasta \
  --output-dir runs/baseline/kmer3_seed42_eval
```

如果环境中已安装 HMMER，可加入冻结的 GvpA profile 做 family 评价：

```bash
python3 evaluation/evaluate_all.py \
  --generated runs/baseline/kmer3_seed42.fasta \
  --profile data/processed/dataset_v1/profiles/PF00741.hmm \
  --output-dir runs/baseline/kmer3_seed42_profile_eval
```

未提供 `--profile` 时 family 评价状态为 `not_run`；提供 profile 但找不到
`hmmsearch` 时状态为 `hmmsearch_unavailable`，不会生成伪造的命中率。

汇总多个 run 的 `metrics.json`：

```bash
python3 evaluation/summarize_runs.py \
  --metrics runs/baseline/aa_frequency_seed42_eval/metrics.json runs/baseline/kmer3_seed42_eval/metrics.json \
  --output runs/model_comparison.csv
```

评价器 v0.1 已计算合法字符、长度范围、exact copy、nearest-train identity/coverage、novelty、unique ratio、pairwise diversity 和 AA composition distance。提供 `--profile` 且HMMER扫描成功时计算family/profile与faithfulness；未运行或工具不可用时相应比例为空，不使用mock分数。该入口的训练参考新颖性是历史指标，正式严格新颖性使用全部165条参考、双向coverage约束的独立闭环评价。

## 新颖性评价模块

独立的序列与结构新颖性评价位于 `novelty_evaluation/`。它修正了短片段高
identity 的 coverage 问题，并支持可选 HMMER profile、PDB CA RMSD、近似
TM-score、GDT-TS 和结构置信度：

```bash
python3 -m novelty_evaluation.evaluate \
  --generated runs/xr1_vae_5ep/generated.fasta \
  --reference data/processed/dataset_v1/all.fasta \
  --output-dir runs/xr1_vae_5ep/novelty
```

结果包括逐序列 `per_sequence_novelty.csv`、集合级 `summary.json` 和可读的
`report.md`。完整参数和结构目录约定见 `novelty_evaluation/README.md`。

## 忠实度扩展评价

专门评测 GvpA 蓝藻蛋白序列忠实度：

```bash
python3 evaluation/evaluate_fidelity.py \
  --generated runs/baseline/kmer3_seed42.fasta \
  --output-dir runs/baseline/kmer3_seed42_fidelity
```

该脚本输出 `fidelity_metrics.json` 和 `per_sequence_fidelity.csv`，按硬忠实度、保守模式忠实度、理化/组成分布忠实度以及 novelty/diversity 上下文汇总。默认会尝试使用冻结的 `PF00741.hmm` 与 `GvpA_core95.hmm`；如果当前环境未安装 HMMER，profile 状态会标记为 `hmmsearch_unavailable`，其余非 HMM 指标仍会正常计算。

同时会输出 `fidelity_report.md`。需要注意：当 HMMER 不可用时，`basic_fidelity_pass_rate` 只表示合法字符、长度和非训练集 exact copy 的基础通过率；严格的 `profile_required_hard_fidelity_pass_rate` 会保留为空，避免把缺失的 profile 证据误解释为已通过。

汇总多个 fidelity 结果：

```bash
python3 evaluation/summarize_fidelity_runs.py \
  --metrics \
    runs/baseline/aa_frequency_seed42_fidelity/fidelity_metrics.json \
    runs/baseline/kmer3_seed42_fidelity/fidelity_metrics.json \
    runs/formal_lstm_50ep_seed42_fidelity/fidelity_metrics.json \
    runs/formal_vae_50ep_seed42_fidelity/fidelity_metrics.json \
  --output runs/fidelity_model_comparison.csv
```

## LSTM/VAE/GAN 入口

已补充 PyTorch 版 LSTM、VAE 与条件 WGAN-GP 训练/生成入口。运行时会自动选择 CUDA（可用时）或 CPU，也可以用 `--device cpu/cuda` 显式指定：

```bash
python3 experiments/train_lstm.py --epochs 5 --output-dir runs/lstm_smoke
python3 experiments/generate_lstm.py \
  --checkpoint runs/lstm_smoke/checkpoint.pt \
  --output runs/lstm_smoke/generated.fasta

python3 experiments/train_vae.py --epochs 5 --beta 0.01 --output-dir runs/vae_smoke
python3 experiments/generate_vae.py \
  --checkpoint runs/vae_smoke/checkpoint.pt \
  --output runs/vae_smoke/generated.fasta

python3 experiments/train_gan.py --epochs 5 --output-dir runs/gan_smoke
python3 experiments/generate_gan.py \
  --checkpoint runs/gan_smoke/checkpoint.pt \
  --output runs/gan_smoke/generated.fasta
```

生成出的 FASTA 可直接交给 `evaluation/evaluate_all.py`。LSTM 支持 `--temperature` 与 `--top-k`；VAE 支持 `--beta` 训练和 `--latent-scale` 生成实验。

GAN 使用适合小样本的条件 WGAN-GP：目标长度从蓝藻训练集的经验分布抽样，生成器学习该长度下各位置的氨基酸分布，判别器接收真实 one-hot 或生成的软分布。长度是显式条件而非模型评价结果，因此比较模型时仍需重点报告家族 profile、保守位点、新颖性与多样性，不能把 GAN 的长度通过率视为其性能优势。`--composition-weight` 是小样本稳定项，`--gradient-penalty`、`--critic-steps` 和生成时 `--temperature` 可用于消融或参数扫描。最终候选输出可用 `--max-hydrophobic-run 7` 排除连续八个或更多疏水残基的序列；这属于明确的候选筛选约束，应与原始 GAN 输出分开报告。

优化训练支持 `--init-checkpoint`、`--weight-decay` 和 `--patience`，可按 `aux_pan_gvpa_v1/training_recipe.md` 完成“辅助预训练 → 蓝藻微调”。VAE 的 `--length-mode empirical` 会从蓝藻训练集的真实长度分布抽样并强制在该长度结束，用于消除 EOS/最大长度偏差；这是一项生成约束，不应当作为模型学到长度分布的证据。GAN 的 `--hydrophobic-run-weight` 可惩罚连续疏水残基，当前蓝藻训练集在“连续 8 个疏水残基”阈值下为 0 条。

已完成的优化实验及统一评价见 `runs/optimization_summary.md` 和 `runs/optimized_model_comparison.csv`。
独立训练 seed 复测及提交判定见 `runs/optimization_retest.md`。

## 最终实验与图表

最终的三目标联合比较在 `runs/integrated_model_evaluation.md`；其中 LSTM、VAE、GAN 使用同一保真筛选规则，再分别解释新颖性、多样性和组成偏差，不采用单一总分。

RQ3 的 ESM-2 表示空间结果位于 `runs/rq3_esm2/`，三个生成采样 seed 的复测和结论位于 `runs/rq3_esm2_seed_retest/`。最终的优化方案对照、固定 checkpoint 参数对照、三目标图、RQ3 汇总图和 VAE 长度修复图位于 `runs/final_figures/`；每张图的正确口径和可直接使用的结论见其中的 `README.md`。

重建最终图表：

```bash
python3 evaluation/build_final_figures.py --output-dir runs/final_figures
```

重跑 RQ3（需要 PyTorch、Transformers、scikit-learn、UMAP 和可下载的 ESM-2 权重）：

```bash
python3 evaluation/analyze_plm_embeddings.py \
  --manifest runs/rq3_seed_manifest.json \
  --output-dir runs/rq3_esm2_seed_retest \
  --device cpu
```

LSTM/VAE 入口已通过 CPU smoke test；GAN 已在 NVIDIA RTX 4060 Laptop GPU 上完成 5-epoch smoke test 和 100-epoch 初测。模型、batch 和 checkpoint 均通过统一的 `device` 参数管理。

中间清洗输出：

- `strict_included.fasta`：严格保留的序列
- `strict_included_metadata.csv`：严格保留序列的元数据
- `removal_log.csv`：每条被排除记录及原因
- `metadata_all.csv`：全部输入记录的审计表
- `cleaning_report.md`：清洗结果说明
- `clustering/cluster_info.csv`：每条保留序列的 95%/90% 簇编号和簇大小
- `clustering/clustering_report.md`：冗余统计与补数据建议

## 限制

GvpA天然高度保守，在90%阈值下会形成相似性连通整体，因此冻结集采用95% identity、80% coverage连通组进行防泄漏划分。165条中按项目决定保留2条MAG和1条uncultured记录，并在metadata中持续标记。`runs/core_closure_v1/`已补充移除这3条后的参考集敏感性分析，仅重算评价参照与校准，不代表按162条重新训练。
