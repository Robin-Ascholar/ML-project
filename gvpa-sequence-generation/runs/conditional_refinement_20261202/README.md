# 条件增强解码实验

日期：2026-12-02。主说明见 [选做6改进与选做7核查](../../../GV02-01_选做6改进与选做7核查_2026-12-02.md)，详细结果见 [refinement_report.md](analysis/refinement_report.md)。本目录不覆盖12月1日实验。

原checkpoint固定，比较scale1和2，保留真实/打乱/无条件三组；3个训练seed和3个采样seed，共10,800条。汇总先平均条件与采样，再按3个训练seed计算样本标准差。强度2是预先固定的探索方案，不是从test筛出的最优值。

`analysis/refined_candidates.fasta` 包含257条计算候选，门槛是两个来源代理判别器一致、PF00741通过、训练core双边覆盖通过、相对165条真实序列严格新颖。不得称功能已验证。

## 复现

从 `gvpa-sequence-generation/` 运行；需要12月1日checkpoint、11月训练core HMM，以及本地缓存的ESM-2 t6_8M。模型/数据/脚本哈希见 `protocol.json`。生成使用GPU，但不重训模型，不下载新数据。

本机训练与ESM环境为 `/home/robin/anaconda3/envs/sglang/bin/python`，分析和绘图使用本机 `python3`（有Numba、scikit-learn和Matplotlib，无PyTorch）。环境不同可统一配置后使用同一个Python。

```bash
python experiments/refine_conditional_generation.py --device cuda --esm-model /path/to/local/esm2 --output /absolute/path/new_refinement_run
python evaluation/analyze_conditional_refinement.py --suite /absolute/path/new_refinement_run --hmmsearch /path/to/hmmsearch
python evaluation/report_conditional_refinement.py --suite /absolute/path/new_refinement_run
python tests/test_optional_refinements.py -v
python tests/test_conditional_generation.py -v
```

本机HMMER分析命令：

```bash
LD_LIBRARY_PATH=/home/robin/anaconda3/pkgs/openmpi-4.1.6-hc5af2df_101/lib:/home/robin/anaconda3/pkgs/gsl-2.7-he838d99_0/lib:/home/robin/anaconda3/envs/np_openblas/lib:/home/robin/anaconda3/lib \
python3 evaluation/analyze_conditional_refinement.py \
  --hmmsearch /home/robin/anaconda3/pkgs/hmmer-3.4-h7d74f8d_5/bin/hmmsearch
```

归档协议记录了原运行机路径与输入哈希。其他机器复跑时使用自己的本地ESM缓存，并指定一个新的绝对输出路径；不要覆盖归档结果。分析和出图的 `--suite` 指向该新路径。只核对已归档成果时可直接运行测试，无需重新生成或下载模型。

单独生成增强条件序列：

```bash
python experiments/generate_guided_conditional.py \
  --checkpoint runs/conditional_generation_20261201/conditional_seed42/checkpoint.pt \
  --condition Nostocales --guidance 2 --seed 42 --count 100 --length 72 \
  --output /tmp/gvpa_guided_nostocales.fasta
```

`--condition` 可用Oscillatoriales。FASTA header的条件是请求，不是预测认证。全部长度由解码强制固定，不是模型自主学习结果。

## 可解释性与限制

两个分支的条件不同，但始终沿同一条已生成前缀计算；增强目标相对对立条件的偏好，不使用外部判别器分数做梯度或筛选后再计算一致率。

新增ESM判别器只在真实train拟合。63条train均属同一95%同源连通簇，group CV不可行，结果文件如实记为空，不随机重分组。两个来源判别器共享标签，不能视为生物学独立证明；历史test只有13条且已被查看，valid仅4条单类序列。真实teacher-forced NLL没有变化。

两张图均提供PNG和SVG；原始FASTA、逐条指标、每采样seed/训练seed汇总、强度配对差值及候选均保留。测试不会要求实验分数必须改善。
