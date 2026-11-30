# RNS 评估优化：结果与复现入口

实际完成日期：2026-11-30。这里保存的是已运行实验，不是待实施计划。

## 先读什么

1. [自动生成的完整报告](RNS_评估优化报告.md)：方法、所有模型、压力对照、敏感性及案例。
2. [组别汇总](group_summary.csv)：查看 LSTM、VAE、GAN 与对照的结果。
3. [测试对照 AUROC](stress_test_auc.csv)：同时保留有利和不利的比较。
4. [逐序列诊断](per_sequence_audit.csv)：追踪每个告警来自什么证据。

## 一句话结论

**RNS 对随机背景相似性有诊断价值，但没有全面优于现有 ESM2 距离；本项目将其加入为互补轴，而不是功能评分或硬过滤器。**

本实验按 [Nature Methods 论文](https://doi.org/10.1038/s41592-026-03028-7)的近邻比例定义独立实现。使用的是 GvpA 局部参照，不是作者的全蛋白空间参考库，也不是原文的完整复现。

## 实际做了什么

- 固定读取 `968be848330b05ce9f993697de2f045577048287` 中的真实数据和模型输出，不切换、合并或覆盖当前 `diversity` 分支。
- 165 条真实序列；三个深度模型各三个采样种子，共 900 条；两个基线共 200 条。
- 13 条 valid 和 13 条 test，各做四种扰动、三个扰动种子，共 312 条配对对照。
- 139 条 train，每条生成 5 个随机排列、重复三个背景种子，共 2,085 条随机参照。
- 总共对 **3,662 条序列实际运行 ESM2**；其中 1,577 条是待评估查询，其余是随机参照。
- 重新运行 PF00741 扫描：固定搜索空间 Z=100、E≤1e-3、最大敏感度。该设置不是历史默认过滤器扫描的逐项复刻。
- 检查 3 个 k × 2 个背景比例 × 3 个背景种子，共 18 组配置。
- 用 13 条 valid 单独校准经验阈值；test 不参与阈值拟合。历史上留出集已用于项目分析，因此不声称这是全新外部盲测。

训练保守性只使用 train 的残基频率；对齐坐标复用已有全体 MAFFT，因此仍存在对齐层面的转导信息。

## 主要发现

### 1. 原有大方向获得补充证据，但不能说是独立功能验证

主设置：k=10，自然:随机参照=1:1，背景 seed=17。

| 模型 | 三个采样组的平均 RNS | RNS 告警率范围 | Profile 通过率范围 |
|---|---:|---:|---:|
| LSTM | 0.040 | 3%—4% | 98%—100% |
| VAE | 0.538 | 52%—55% | 96%—97% |
| GAN | 0.765 | 68%—81% | 100% |

18 组配置中，三个模型按采样组平均的 RNS 顺序均为 LSTM < VAE < GAN。但阈值随背景和 k 在 0.58—0.94 间变化，不能把某个阈值跨参照库复用。

RNS 与最近 train 距离都源于同一 ESM2，不能说成两个独立生物学验证器。

### 2. 组成相同，序列顺序仍可造成明显差异

测试集完全打乱对照保持原序列的长度和精确氨基酸组成：

- 组成 L1 的 AUROC 为 **0.500**，无法区分这种配对扰动。
- RNS 的 AUROC 为 **0.995**。
- 最近 train 距离的 AUROC 为 **1.000**。

因此，结果支持 ESM2 表示具有超出组成统计的顺序敏感性，但不支持“RNS 总体比距离更强”。

### 3. Profile 通过不能覆盖全部扰动敏感性

保留训练高保守位置、打乱其余位置的 39 条测试对照中，PF00741 通过率为 **100%**；RNS AUROC 为 **0.748**，最近 train 距离为 **0.846**。

采用各自 valid-only 经验 95% 分位阈值时，RNS 告警率为 **38.5%**，距离告警率为 **23.1%**。这个固定阈值结果与总体 AUROC 应一起报告，不能只选较好的一项。

这里的对照只有 13 个父序列，每个派生三次，不是 39 个独立生物学样本；也没有实验确认它们无功能。

### 4. 同样突变四个位点，位置有影响

测试集保守位点突变与可变位点突变的平均 RNS 分别约 **0.413 / 0.046**；父序列平均配对差值约 **0.367**。

两组均通过 profile，说明二元 profile 判定不能表达这些变化。需要同时说明：两组替换残基的组成变化并非完全匹配，且父序列间仍同源，因此不是结构或功能因果证明。

### 5. 真实序列也会触发 RNS 告警

验证集真实序列 `WP_015224598.1` 的 RNS 为 **0.7**，高于本设置的阈值 0.58，但它仍是冻结的真实参考序列并通过 profile。

所以高 RNS 应触发复查，而不是直接淘汰；RNS=0 也不代表功能通过。

## 已落地的评价优化

1. 增加可复用的 RNS 计算、父序列与自身近邻排除。
2. 显式控制背景比例、近邻数和背景随机种子。
3. 将 valid 阈值校准与 test 评估分开，不再把真实序列告警率强制归零。
4. 保留“距离 / RNS”双轴及冲突，不用一个总分掩盖不一致。
5. 增加针对任意新 FASTA 的评分入口，使用已冻结的参照和阈值，不按候选重新拟合。
6. 保留数据、模型权重、输入序列、代码与参数的哈希溯源。

## 环境与模型

实际运行环境：Python 3.9.25、PyTorch 2.1.2+cu121、Transformers 4.30.2、NumPy 1.21.0、PyHMMER 0.11.4、psutil 5.9.8；GPU 为 RTX 4060 Laptop 8GB。

从 `gvpa-sequence-generation/` 运行以下命令。建议使用单独的 Python 3.9—3.11 环境，先安装适合本机的 PyTorch，再安装：

```bash
python -m pip install -r requirements-rns.txt
```

模型为 `facebook/esm2_t6_8M_UR50D`，固定 revision：

```text
c731040fcd8d73dceaa04b0a8e6329b345b0f5df
```

`model.safetensors` 的 SHA256 必须为：

```text
24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189
```

联网时，可用 Hugging Face Hub 下载到仓库外的缓存目录：

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="facebook/esm2_t6_8M_UR50D",
    revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
    local_dir="/path/to/esm2_t6_8M_UR50D",
    allow_patterns=[
        "config.json", "model.safetensors", "vocab.txt",
        "special_tokens_map.json", "tokenizer_config.json",
    ],
)
```

`/path/to/...` 是占位路径，必须换成本机实际模型目录。真正的推理入口只从本地加载模型，不会静默联网或换用别的模型。

## 从头复现

先确认本地 Git 对象包含固定源提交（可用 `git show 968be848:README.md` 检查；若缺失需正常获取远端 main 历史），然后：

```bash
python evaluation/audit_rns.py \
  --source-ref 968be848330b05ce9f993697de2f045577048287 \
  --model-dir /path/to/esm2_t6_8M_UR50D \
  --device cuda \
  --output-dir runs/rns_audit_reproduced
```

没有 GPU 时使用 `--device cpu`。默认 1,000 次父序列 bootstrap。相同输入可复用带序列哈希的嵌入缓存，不同输入必须使用新输出目录。

## 给新候选增加 RNS 诊断

```bash
python evaluation/score_rns.py \
  --generated /path/to/new_candidates.fasta \
  --audit-dir runs/rns_audit_v1 \
  --model-dir /path/to/esm2_t6_8M_UR50D \
  --device cuda \
  --output-dir runs/new_candidates_rns
```

输出为 `per_sequence_rns.csv` 和带参照哈希的 `metadata.json`，不会覆盖输入 FASTA，不会重新校准阈值，也不会输出功能通过/失败结论。

本次另外用 `valid.fasta` 验证了通用评分入口，其 13 条结果与完整审计一致；产物在 `scorer_smoke_valid/`，属于接口回归测试，不是额外独立实验。

## 测试与一致性检查

```bash
python -m unittest discover -s tests -p 'test_rns*.py' -v
```

本次执行了 33 项测试，包括背景与查询分离、锁定位点保持、组成保持、突变数量、校准集边界、真实告警不归零、数据完整性及通用评分入口回归。

本次新算嵌入还与历史 1,065 条保存嵌入逐项比对，最大分量误差约 **3.85e-7**，小于预设的 1e-4 容差。

## 科学图

- [测试压力对照的 AUROC](figures/01_test_stress_auc.svg)
- [距离与 RNS 双轴诊断](figures/02_distance_rns_joint.svg)
- [各组告警率及 profile](figures/03_group_alert_rates.svg)
- [18 组配置的敏感性](figures/04_rns_sensitivity.svg)

## 仍然不能声称的结论

- 没有验证真实功能、折叠、表达或气囊组装。
- 没有证明 RNS 全面优于现有指标。
- 经验阈值没有分布无关覆盖保证。
- 没有把不同采样种子当作独立训练种子。
- 没有根据这次压力测试重新训练生成器，因而不宣称生成器本身已提升。
- 这里完成的是“评价压力测试及诊断流程优化”；质量—覆盖候选选择是另一个实验，不在本次完成范围内。
