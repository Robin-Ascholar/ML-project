# ML-project

机器学习综合实践项目仓库。当前项目为 **GV02-01：蓝藻 GvpA 蛋白序列生成**。

分支整合见 [2026-12-03 合并记录与验证](gvpa-sequence-generation/docs/integration_20261203/README.md)：合入忠实度、新颖性、RNS、Soft-QD、VAE修复和必做实验闭环，保留各实验的原始协议与结果。

最新补充见 [2026-12-03 ProteInfer公开功能模型代理实验](gvpa-sequence-generation/runs/optional7_proteinfer_20261203/README.md)：已完成真实外部模型的GO预测，但不是课程指定GV01-02／GV01-03模型或生物功能验证，不作为第三项正式选做成果。

[2026-12-02 选做6改进与选做7核查](GV02-01_选做6改进与选做7核查_2026-12-02.md)：固定条件增强解码获得两种序列判别器支持，保留负对照和质量代价；当时的功能预测接入准备不计作完成实验。

原始条件实验见 [2026-12-01 选做6：分类群条件生成](GV02-01_选做6_分类群条件生成_2026-12-01.md)，支持有限的目级来源控制，不等同于精确物种或功能控制。

此前结项补强见 [2026-11-25 结果与汇报建议](GV02-01_结项补强结果与汇报建议_2026-11-25.md)，任务与验收见 [结项补强计划](docs/plans-and-discussions/GV02-01_结项补强任务与验收计划_2026-11-25.md)。

此前的数据、模型与研究主线见 [2026-10-11 项目索引](GV02-01_最终项目索引_2026-10-11.md)；其中单次模型结果属于历史口径，最终训练稳定性使用 11 月补强的三 seed 结果。

项目历次任务计划、研究设计和阶段记录集中在[方案与讨论归档](docs/plans-and-discussions/README.md)。

## 选做交付范围

正式选做部分为实验5和6，不把实验7的接入准备计作完成成果。

| 实验 | 已有证据 | 结论边界 |
|---|---|---|
| 5 约束生成 | [约束与优化对照](gvpa-sequence-generation/runs/final_figures/README.md)：VAE的91 aa上限堆积由47%降至0；GAN家族命中率由85%升至100%，多样性下降 | 这是多个组件的组合比较，不能将全部收益归因于某一项约束；家族命中不等于功能 |
| 6 条件生成 | [增强解码与负对照](GV02-01_选做6改进与选做7核查_2026-12-02.md)：k-mer一致率64.7%→85.6%，ESM-2一致率56.4%→66.0%，负对照约50% | 目级来源特征的有限控制，不是精确物种或功能控制；按相同的三训练seed、三采样seed口径比较 |

完整实验代码、checkpoint、原始生成FASTA、逐条评价和图表保存在 `gvpa-sequence-generation/`。运行说明见 [结项补强](gvpa-sequence-generation/runs/closure_20261125/README.md)、[条件生成](gvpa-sequence-generation/runs/conditional_generation_20261201/README.md) 和 [条件增强解码](gvpa-sequence-generation/runs/conditional_refinement_20261202/README.md)。真实与辅助数据保持原冻结版本。
## 必做实验补强与评价闭环

- [2026-12-01：LSTM受控消融、修复VAE候选闭环、统一评价与RQ3校准](gvpa-sequence-generation/runs/core_closure_v1/README.md)
- 实验运行时采用独立、冻结的协议，不覆盖历史模型或他人选做模块；现已集成到主分支，保留VAE与候选选择中的不利结果。

## VAE 正确性修复与潜变量诊断

- [2026-12-01：padding 修复、六次配对训练与实测结果](gvpa-sequence-generation/runs/vae_padding_v1/README.md)
- 正确性修复已通过不变性检查；生成的新颖性、多样性和复制率改善，但 RNS 和组成偏差未同步改善。

## GvpA：可信多样性探索

面向 GV02-01 蓝藻 GvpA 序列生成，新增 RNS 评价压力测试和 Soft-QD 候选集合选择。

- [成果导航、主要结论与贡献边界](gvpa-sequence-generation/docs/trusted_diversity/README.md)
- [RNS 实验报告与复现](gvpa-sequence-generation/runs/rns_audit_v1/README.md)
- [Soft-QD 实验报告、图表和候选 FASTA](gvpa-sequence-generation/runs/soft_qd_v1/README.md)
- [新建分支与手动上传步骤](gvpa-sequence-generation/docs/trusted_diversity/UPLOAD_GUIDE.md)

RNS/Soft-QD两项是已运行的计算实验，不等于真实功能验证或生成器重训；另列的VAE修复与LSTM受控消融包含独立重训。
