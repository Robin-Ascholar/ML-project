# ML-project
A machine-learning project

## VAE 正确性修复与潜变量诊断

- [2026-12-01：padding 修复、六次配对训练与实测结果](gvpa-sequence-generation/runs/vae_padding_v1/README.md)
- 正确性修复已通过不变性检查；生成的新颖性、多样性和复制率改善，但 RNS 和组成偏差未同步改善。

## GvpA：可信多样性探索

面向 GV02-01 蓝藻 GvpA 序列生成，新增 RNS 评价压力测试和 Soft-QD 候选集合选择。

- [成果导航、主要结论与贡献边界](gvpa-sequence-generation/docs/trusted_diversity/README.md)
- [RNS 实验报告与复现](gvpa-sequence-generation/runs/rns_audit_v1/README.md)
- [Soft-QD 实验报告、图表和候选 FASTA](gvpa-sequence-generation/runs/soft_qd_v1/README.md)
- [新建分支与手动上传步骤](gvpa-sequence-generation/docs/trusted_diversity/UPLOAD_GUIDE.md)

以上是已运行的计算实验，不等于真实功能验证或生成器重训。
