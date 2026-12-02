# 选做6交付核验

日期：2026-12-01；以下检查已实际运行通过。

- PyTorch 环境运行 `tests/test_conditional_generation.py -v`：11 项通过。
- 主数据 `dataset_v1/checksums.sha256`：全量检查通过。
- 辅助数据 `aux_pan_gvpa_v1/checksums.sha256`：全量检查通过。
- 9 个训练 checkpoint 与清单哈希一致；每次日志包含1–100 epoch。
- 18 份生成文件，共1,800条标准氨基酸序列，每条72 aa。
- 单独生成 CLI 重新加载 seed42 真实条件模型，请求 Nostocales，100条序列逐条复现保存的输出。
- 无条件组在相同随机流下切换请求标签，三个 seed 的两份输出逐条完全相同。
- 逐条指标、条件汇总、seed 汇总及均值/样本标准差一致；分析输入、代码与结果快照哈希一致。
- 三张 PNG/SVG 图已由实际结果表生成，PNG 已人工检查可读性；没有手填替代测量值。
- Python 新增分析、出图、生成和测试入口编译检查通过；`git diff --check` 通过。

运行中仅出现环境已有的 `pynvml` 弃用警告，未导致训练、生成或测试失败。未执行 Git 提交、推送或分支合并。
