# 不合并分支的必做实验补强

日期：2026-12-01。用户要求暂不整合分支，避免影响其他人正在完成的选做模块。

本次仅新增独立实验、评价和测试。通过固定 Git 提交 `968be848330b05ce9f993697de2f045577048287` 读取 LSTM/GAN 类和数据，不把其他分支文件复制覆盖到当前模型入口，也不修改任何历史实验。

## 结果入口

- [实测结论与复现说明](../../runs/core_closure_v1/README.md)
- [完整报告](../../runs/core_closure_v1/必做实验补强与评价闭环报告.md)
- [LSTM 三臂消融](../../runs/core_closure_v1/lstm_ablation_summary.csv)
- [修复 VAE 参数全表](../../runs/core_closure_v1/vae_sweep_summary.csv)
- [等预算候选集合](../../runs/core_closure_v1/library_summary.csv)

这里完成的是科学证据和评价闭环，不代表已经完成跨分支集成。旧入口的统一问题仍保留待后续处理。

## 手动上传

仓库根目录执行，仅预览：

```bash
git add --dry-run --pathspec-from-file=gvpa-sequence-generation/docs/core_closure/upload_manifest.txt
```

核对后才暂存、检查、提交并推送：

```bash
git add --pathspec-from-file=gvpa-sequence-generation/docs/core_closure/upload_manifest.txt
git diff --cached --stat
git diff --cached --check
git commit -m "feat: close required GvpA experiments with controlled ablation and unified evaluation"
git push origin feature/gvpa-trusted-diversity
```

没有自动执行这些 Git 写操作。新清单不包含他人的选做模块、本地旧讨论稿、PDF、环境或 rd 压缩包。运行目录的 `.native/` 只存本机编译加速文件，已经忽略，不上传。
