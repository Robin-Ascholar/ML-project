# 必做实验补强：结果入口

实际运行日期：2026-12-01。没有合并分支，没有更改他人选做模块，没有覆盖历史实验，也没有自动提交或推送。

先读 [完整实测报告](必做实验补强与评价闭环报告.md)。

## 最值得注意的结果

1. **辅助数据的作用有更直接的证据。** 同等预训练更新量下，辅助集预训练相对蓝藻重复预训练，合格且新颖的原始产出率由 **9.33% → 38.00%**；profile通过率为 **99.67% / 99.33%**，训练复制率由 **20.67% → 1.33%**。这是三个独立训练种子的描述均值，不是显著性检验或功能验证。
2. **VAE仍有取舍。** 修复后的三个检查点完成九组采样配置、共2,700条输出；没有配置在跨种子平均profile上达到项目原有0.95筛选线。提高温度通常增加新颖性、多样性，同时提高RNS和偏移风险，没有据测试结果偷偷替换默认配置。
3. **VAE修复已接入候选集合闭环。** 七池均为LSTM 300＋VAE 300＋GAN 300原始记录；各选50条。三个VAE配对训练种子的Soft-QD测试覆盖均提高，但新颖性、多样性或质量不是每个种子都提高，负面结果完整保留。
4. **统一了原来不同的新颖性口径。** 历史池的双参考Soft-QD严格NW新颖率为 **22.0%**，质量排序为 **13.2%**；这不是旧报告的编辑新颖比例，两者不应混用。
5. **RQ3已独立校准。** 带宽只用train、距离阈值只用valid；test只评估，真实序列告警不强制归零。完成高维MMD和565条记录的t-SNE。修复VAE的MMD仍未改善，不能宣称全面质量提升。
6. **筛选成本已记录。** GAN三组各保留100条，实际尝试103、100、101条；保存每次尝试和拒绝理由，过滤前后分别评价。

另外完成：三条provisional来源的**评价参考集**敏感性（不是移除后重训），以及VAE聚合潜变量矩诊断。后者提示不能直接假设聚合后验为独立标准正态，但没有据此认定因果或盲目改KL。

另列**467条已知自然序列**的敏感性评价：将302条辅助序列也纳入新颖性参照，检查是否把复制辅助集误叫作新颖性。原165条主口径不变；结果见完整报告的“防止把复制辅助集误叫作新颖性”。

本次LSTM三臂生成结果在467条参照下的主要新颖性结论不变；辅助预训练组未出现辅助序列的完全复制。这个结论仅针对本次已保存样本，不代表所有未来采样都不会复制。

## 实际运行规模

- 9个LSTM微调检查点，两个预训练臂每个种子都匹配560次预训练更新，三个臂都微调150步。
- 7,265条统一查询记录、74个组；复用已有相同序列嵌入，新增实际ESM2推理2,556条唯一序列。
- 7个等原始预算池 × 8种方法，共462次选择，每次50条；随机和质量并列排序各重复30次。
- 记录数包含真实序列、历史复用和重复序列，不是7,265个独立生物学样本。

## 验证

新增43项检查，连同已有95项，共 **138项测试全部通过**，无跳过项（实测17.742秒）。包括真实训练产物、相同初始权重与微调顺序、等更新量、valid选点、冻结来源、采样中心回归、GAN拒绝流、逐序列新颖性分母、462次选择的预算与FASTA一致性、RQ3校准、467条参照审计和代码/产物哈希。

四张SVG也通过XML解析；本轮没有修改历史模型和旧实验。见 [验证记录](validation.json)。通过测试不等于完成生物学验证或全新环境复现。

## 输出索引

| 文件 | 内容 |
|---|---|
| `unified_group_metrics.csv` / `per_sequence_metrics.csv` | 统一合法性、长度、profile、严格新颖性、复制、多样性、RNS与距离 |
| `lstm_training_log.csv` / `lstm_training_summary.json` | 三臂训练、初始权重和微调顺序校验、valid选点依据 |
| `lstm_ablation_summary.csv` / `lstm_paired_effects.csv` | 独立训练种子的均值、范围和配对差 |
| `lstm/` | 新检查点与生成FASTA，历史LSTM不被替换 |
| `vae_sweep_design.csv` / `vae_sweep_summary.csv` | 九组预设采样配置，三个修复检查点 |
| `vae_prior_moment_diagnostics.csv` | TRAIN聚合后验均值、方差、相关性与矩匹配KL |
| `gan_filter_attempts.csv` / `gan_filter_summary.csv` | 每次实际尝试、最长疏水连续片段及接受成本 |
| `library_pool_audit.csv` / `library_exclusions.csv` | 每池相同原始预算与统一排除规则 |
| `library_selection_metrics.csv` / `library_summary.csv` | 462次选择及分布汇总，不把随机区间当功能置信区间 |
| `library_selections.csv` / `libraries/` | 完整选择轨迹和各方法代表FASTA |
| `library_paired_effects.csv` | packed减legacy的逐种子、逐策略差异 |
| `rq3_calibration.json` / `rq3_distribution_metrics.csv` | train-only带宽、valid-only阈值、train/test MMD |
| `tsne_coordinates.csv` / `tsne_metadata.json` | t-SNE输入、坐标、哈希、参数，仅做可视化 |
| `provisional_reference_sensitivity.csv` | 165→162条参照时的严格新颖性与距离敏感性 |
| `auxiliary_known_reference_summary.csv` / `auxiliary_known_reference_per_sequence.csv` | 165→467条已知参照，排查辅助集复制与近重复 |
| `*_metadata.json` | 固定Git来源、输入/代码/检查点相关记录和哈希 |

## 科学图

- [ESM2 t-SNE](figures/01_tsne.svg)
- [LSTM训练量受控消融](figures/02_lstm_ablation.svg)
- [修复VAE的三目标采样权衡](figures/03_vae_tradeoff.svg)
- [修复VAE进入等预算集合后的配对结果](figures/04_library_paired.svg)

SVG可直接在浏览器查看，不依赖matplotlib。

## 复现

在 `gvpa-sequence-generation/` 目录执行，先安装适合本机的PyTorch，再安装：

```bash
python -m pip install -r requirements-core-closure.txt

PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python experiments/run_core_closure.py --stage all \
  --output-dir runs/core_closure_reproduction --device cuda \
  --model-dir /path/to/esm2_t6_8M_UR50D

python evaluation/report_core_closure.py --output-dir runs/core_closure_reproduction

PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover -s tests -v
```

前置产物为已有 `runs/rns_audit_v1/`、`runs/vae_padding_v1/` 与Git提交 `968be848330b05ce9f993697de2f045577048287`。模型目录需替换成自己的冻结ESM2目录；不需要在线重新训练或下载其他蛋白模型。无GPU可用 `--device cpu`，跨设备浮点结果可能略有差异。

训练默认拒绝写入非空目录；已完整评价的目录拒绝再次覆盖。未完成的评价可以通过 `--stage evaluate` 继续，并只复用输入哈希一致的嵌入。报告脚本只重建本目录约定的派生表格和报告。

本机使用Python 3.9.25、PyTorch 2.1.2+cu121、NumPy 1.21.0、scikit-learn 1.3.2，GPU为RTX 4060 Laptop；GAN成本诊断显式用CPU。不宣称已在全新干净环境逐位复现。

## 未越界的事项

- 未合并分支；没有替换当前旧LSTM/GAN入口。后续集成仍需处理。
- 没有完整拆解GAN每个训练罚项；本轮重点为更严格的LSTM数据/训练量消融与GAN输出过滤成本。
- 没有加入KL预热、改先验或自动选择“最佳”VAE参数。
- 没有完成真实功能、折叠、表达或气囊组装验证。
- 历史上已研究过留出数据，因此本次是规范重评，不是全新外部盲测。

新文件的[手动上传清单](../../docs/core_closure/upload_manifest.txt)已经单列；不要使用上一轮VAE上传清单，否则会漏掉本轮新增文件。
