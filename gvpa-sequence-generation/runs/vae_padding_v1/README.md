# VAE padding 修复与潜变量使用诊断

实际执行日期：2026-12-01。本目录为新实验，不覆盖历史 VAE、RNS 或 Soft-QD 结果。

先看 [完整受控实验报告](VAE_padding修复与潜变量诊断报告.md)。

## 先看实际结论

| 主设置指标 | 旧编码 legacy | 修复 packed |
|---|---:|---:|
| PF00741 通过率 | 91.22% | 93.67% |
| 严格新颖率 | 45.22% | 55.56% |
| 原项目成对多样性 | 0.1683 | 0.2147 |
| 完全复制训练序列比例 | 4.78% | 2.44% |
| 氨基酸组成 L1（低好） | 0.1152 | 0.1252 |
| RNS（低：随机背景近邻少） | 0.3768 | 0.4751 |

表格是 3 个训练种子、每个训练种子 3 个采样组的描述均值。新颖性和多样性在三个配对训练中均提高，复制率均下降；profile 并非每个种子都提高（seed=42 略降），总体也没有稳定越过原项目 95% 的组级筛选线。

**结论是“正确性修复有效、探索增加，但分布偏移也增大”，不是全面质量提升。** RNS 和组成偏差变差的结果如实保留，没有为追求好看数字再挑种子、温度或检查点。

### 潜变量有没有被使用？

- 修复版所有训练／验证／测试批次追加 20 PAD 后，μ/logvar 最大差为 0；旧版 μ 最大差约 2.303。
- 固定长度、固定解码随机数，只改变 z 时，平均编辑差异从 0.3798 变为 0.5081；相同 z＋相同随机数的负对照全部输出一致。
- 固定真实前缀时，修复版 test 的平均 token NLL：posterior μ=1.0333，零向量=1.1434，打乱 μ=1.0535，标准 prior=1.2000。说明解码依赖 z，但不能证明所有潜变量都具有有用或可解释的功能信息。
- 贪心解码只改变 z 时，修复版也有不同输出；不过唯一比例不是每个种子都提高。

因此没有依据简单归因为“完全不使用潜变量”。本轮没有混入 KL 预热等第二项改动。

额外复核：旧编码训练 seed=42、采样 seed=42 的 100 条主设置序列，与冻结历史主 VAE FASTA 按顺序 100/100 一致。这不等于所有 GPU 浮点运算逐位复刻。

本次新增 26 项检查，与已有 69 项合计 **95 项测试通过**，无跳过项。包含真实训练产物的 padding 不变性、配对初始权重／批序、严格新颖性逐序列重建、原历史主样本一致性、CPU/CUDA 随机性控制，以及训练／生成命令的完整往返与防覆盖检查。

## 图表

![配对生成质量](figures/01_generation_comparison.svg)

![潜变量干预](figures/02_latent_interventions.svg)

图示为描述均值，不是统计显著性或生物学验证。逐训练种子差异见完整报告与 CSV。

## 本次改动

1. `src/models/vae.py` 默认使用真实输入长度打包编码，排除尾部 PAD 的影响；新增独立 `encode` 接口。输入长度包含 BOS，不包含 PAD。
2. 保留 `encoder_mode=legacy_padded`，仅用于旧行为对照。参数键与形状不变，历史 state_dict 能严格加载；但加载旧权重不能冒充重新训练后的修复模型。
3. 为潜变量诊断提供显式 z、显式解码随机数和贪心生成接口。正常采样仍使用 multinomial，未改成贪心解码。
4. 给训练／生成 CLI 增加编码方式、长度模式与检查点配置，拒绝静默覆盖已有检查点或 FASTA。

没有加入新的网络、KL 预热、额外损失或调参搜索；这样才能隔离 padding 修复本身的影响。

## 受控实验

- 来源固定为 `968be848330b05ce9f993697de2f045577048287` 的 train/valid/test=139/13/13；复制到本实验 `inputs/` 并校验，不修改冻结数据。
- 训练种子 42、7、123；每个种子训练 legacy/packed 两组，共 6 次独立训练、每次 50 轮。
- 每一对的初始参数 SHA256、每轮训练样本顺序 SHA256 一致。
- 网络：embedding=64、hidden=128、latent=32；batch=32、lr=0.001、AdamW weight_decay=0.01、β=0.01。
- 采用历史主实验的末轮检查点规则；验证最优轮数仅记录，不用于回选主结果。beta 的 KL 项为逐潜变量维度平均，不能与“逐序列求和”的 beta 数字直接比较。
- 每个模型以三个采样种子各生成 100 条经验长度样本；另生成 100 条自由长度样本。共 2,400 条，先固定设计再查看效果。
- 经验长度控制两组一致，100% 长度合规是外加约束，不能说成修复后模型学到了正确长度。
- profile 与前次 RNS 一致：PF00741、固定 Z=100、E≤1e-3、最大敏感度；不与历史默认 CLI 扫描混为完全相同的设置。

## 怎样检查潜变量

- **Padding 不变性：**相同输入追加 20 PAD，检查 μ/logvar 是否变化。
- **潜变量统计：**KL、μ 跨序列方差、posterior 标准差、启发式 active units。
- **Teacher forcing：**真实前缀固定，分别使用 posterior μ、零向量、打乱 μ、标准 prior，记录逐序列 NLL。
- **自由生成干预：**固定长度和解码随机数，只改变 z；另固定 z、只改变解码随机数。
- **负对照：**相同 z＋相同解码随机数必须得到相同输出。
- **贪心干预：**去掉解码采样噪声后，检查不同 z 是否仍产生不同序列。

这些诊断不能单独证明“没有后验坍塌”，也不证明潜空间具有功能可控性。非零 KL、输出不同或某个 active-units 阈值都不能作为唯一判据。

## 主要文件

| 文件 | 用途 |
|---|---|
| `VAE_padding修复与潜变量诊断报告.md` | 方法、实测表格及解释边界 |
| `training_summary.json` / `training_metadata.json` | 六次训练、初始权重、协议、来源和实现校验 |
| `generation_metrics.csv` | 每组训练／采样／长度模式的统一评价 |
| `paired_training_effects.csv` | 先平均采样种子，再做每个训练种子的 packed−legacy 差值 |
| `per_sequence_generation.csv` | 逐序列 profile、冻结 RNS 和严格新颖性／覆盖度记录 |
| `posterior_summary.csv` / `posterior_per_sequence.csv` | 潜变量统计与 padding 敏感性 |
| `teacher_forcing_nll.csv` | 固定真实前缀的 z 干预 |
| `latent_interventions.csv` / `latent_intervention_sequences.csv` | 固定随机数的生成诊断和实际序列 |
| `legacy_padded_seed*/` / `packed_seed*/` | 新检查点、完整训练日志、生成 FASTA 和 posterior 参数 |
| `generation_embeddings.npz` | 本次重新推理得到的冻结 ESM2 嵌入（启用 RNS 时） |
| `evaluation_metadata.json` | 评价代码、输入和检查点的校验与配置 |

序列新颖性使用项目严格定义：相对于全部 165 条自然序列，是否存在 identity≥0.95 且双边 coverage≥0.80 的近重复。合法且长度合规的序列才进入严格新颖率分母，分母另行报告。对齐采用项目 NW 方法，不称作 BLAST。

## 复现命令

在 `gvpa-sequence-generation/` 中执行。训练和常规评价依赖见 `requirements-vae-padding.txt`；启用冻结 ESM2/RNS 时还需要 `requirements-rns.txt` 和前次审计。

完整运行到新的目录：

```bash
PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python experiments/run_vae_padding_ablation.py \
  --stage all \
  --device cuda \
  --output-dir runs/vae_padding_reproduction \
  --model-dir /path/to/esm2_t6_8M_UR50D
```

不启用 ESM2/RNS，去掉 `--model-dir`；不需要下载任何新模型。无 GPU 时使用 `--device cpu`，数值可能有小幅差异，不能据此宣称生物学差异。

已完成训练，只重新评价：

```bash
PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python experiments/run_vae_padding_ablation.py \
  --stage evaluate --resume --output-dir runs/vae_padding_v1 \
  --model-dir /path/to/esm2_t6_8M_UR50D
```

`--resume` 默认复用配置一致的完整新检查点；`--rerun-training` 是显式重新生成当前实验检查点的开关，不应对历史模型目录使用。普通训练和生成入口则拒绝覆盖已存在产物。

精确 NW 对齐可用系统 `g++` 自动编译加速；编译文件在 `.native/`，已忽略、不上传。未安装编译器时有精确 Python 后备实现，但大批次会明显变慢。

潜变量共同随机数诊断在 PyTorch 2.1 的确定性 CUDA 模式下，使用 CPU 对少量类别概率做累积，再回到 GPU；不关闭全局确定性设置，也不改变训练计算。

运行全部回归测试：

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover -s tests -v
```

本地实际使用 `/home/simpleedu/miniconda3/envs/linearrag/bin/python`；PyHMMER 从此前实验的临时依赖目录载入。这只是本次运行记录，其他机器应正常安装依赖，不需要复刻 `/tmp` 路径。

## 本次新增改动如何上传

没有自动提交或推送。新改动另列在 `docs/vae_padding/upload_manifest.txt`，不要只沿用之前 RNS/Soft-QD 的旧清单，否则会漏掉 VAE 模型、训练入口和新实验。

在仓库根目录可先预览：

```bash
git add --dry-run --pathspec-from-file=gvpa-sequence-generation/docs/vae_padding/upload_manifest.txt
```

只包含新修复及结果，不包含本地环境、`.native/` 编译文件或历史讨论稿。
