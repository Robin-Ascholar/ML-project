# Optional 6 — taxonomic-order conditional generation

日期：2026-12-01。结论与限制先看 [项目说明](../../../GV02-01_选做6_分类群条件生成_2026-12-01.md) 与 [完整报告](analysis/conditional_generation_report.md)。

## 实验口径

两条件为 Nostocales / Oscillatoriales。固定100 epoch、三个训练 seed、真实/打乱/无条件三组，共9个 checkpoint、18份生成 FASTA、1,800条输出。长度72 aa是强制约束。协议和输入哈希见 `protocol.json`，不修改原始冻结划分。

`analysis/summary.csv` 对两个条件等权平均，再对三个训练 seed 取均值±样本标准差。逐 seed、逐条件、逐序列结果分开保留。外部判别器只拟合真实 train，与生成器分开训练，但不构成独立的生物学验证。

`conditional_family_target_novel_candidates.fasta` 是三重计算门槛通过后按条件精确去重的97条候选，不代表实验验证的功能序列。

## 重跑

以下命令在 `gvpa-sequence-generation/` 运行。训练需要 PyTorch；分析需要 NumPy、Numba（可选加速）、scikit-learn、joblib 和 HMMER；图表需要 Matplotlib。脚本不会下载新数据。

本机 PyTorch 环境为 `/home/robin/anaconda3/envs/sglang/bin/python`；本机 `python3` 包含分析/绘图依赖，但没有 PyTorch。其他机器应使用自己配置好的环境。需要保留 `runs/closure_20261125/lstm_pretrain_seed{42,7,123}/checkpoint.pt`，其内容哈希在协议中固定。

```bash
python experiments/run_conditional_generation.py --device cuda
python evaluation/analyze_conditional_generation.py --hmmsearch /path/to/hmmsearch
python evaluation/plot_conditional_generation.py
python tests/test_conditional_generation.py -v
```

训练脚本存在匹配协议的 checkpoint 时重载，不重复训练；协议不匹配则拒绝覆盖，应另设 `--output-dir`，并让分析/出图使用相应的 `--suite`。

本机 HMMER 可执行文件：`/home/robin/anaconda3/pkgs/hmmer-3.4-h7d74f8d_5/bin/hmmsearch`。该包需要下列动态库路径，使用时按实际安装位置调整：

```bash
LD_LIBRARY_PATH=/home/robin/anaconda3/pkgs/openmpi-4.1.6-hc5af2df_101/lib:/home/robin/anaconda3/pkgs/gsl-2.7-he838d99_0/lib:/home/robin/anaconda3/envs/np_openblas/lib:/home/robin/anaconda3/lib \
python3 evaluation/analyze_conditional_generation.py \
  --hmmsearch /home/robin/anaconda3/pkgs/hmmer-3.4-h7d74f8d_5/bin/hmmsearch
```

## 单独请求一个条件

```bash
python experiments/generate_conditional_lstm.py \
  --checkpoint runs/conditional_generation_20261201/conditional_seed42/checkpoint.pt \
  --condition Nostocales --num-seqs 100 --length 72 --temperature 1.0 --seed 42 \
  --output /tmp/gvpa_optional6_nostocales.fasta
```

`--condition` 可替换为 `Oscillatoriales`。FASTA 中是“请求条件”，不能当成对输出序列的真实来源认证。不要加载不可信的 PyTorch/joblib 文件。

## 图表

1. `01_condition_controls_and_quality`：条件一致率、Profile、三重交集。点是训练 seed，误差线是三个 seed 的样本标准差；不是1,800个样本的置信区间。
2. `02_paired_switch_and_heldout_likelihood`：固定随机流切换条件后的判别概率变化、Hamming距离，以及真实 test 的条件似然差。NLL差为正表示真实条件优于交换条件，包含 EOS。
3. `03_train_selected_kmer_patterns`：特征由真实 train 的判别器系数预选；生成数据合并三个 seed。它是对判别器局部模式的描述，与主要判别评价相关，不是独立功能证据。

每张提供 PNG 和 SVG。展示样例在 `analysis/illustrative_pairs.*`，明确经过双条件门槛与概率变化排序选取，不能替代全量统计。

## 验证

`tests/test_conditional_generation.py` 检查零条件初始化与原模型一致、条件改变 logits、合法固定长度与确定性、非法参数、标签精确匹配、原输入/实现哈希、9次训练预算、18份生成输出、无条件配对完全相同，以及汇总均值和样本标准差。测试不要求模型达到预期科学结论。

完整分析的输入、输出和依赖版本见 `analysis/metadata.json`；训练环境见 `environment.json`。

本次实际执行的检查及结果见 [validation.md](validation.md)。
