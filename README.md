# ML-project
A machine-learning project

## 必做实验补强与评价闭环

- [2026-12-01：LSTM受控消融、修复VAE候选闭环、统一评价与RQ3校准](gvpa-sequence-generation/runs/core_closure_v1/README.md)
- 不合并分支，不覆盖历史模型或他人选做模块；保留VAE与候选选择中的不利结果。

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
