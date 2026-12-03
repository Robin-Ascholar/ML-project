# 本次提交范围：VAE验证、严格新颖性与模型/产物加载

本清单基于`d3c8fbec799ecd779031bff6a6350780d9136b6e`的main，按用户指定仅打包四项核心工程修改及其依赖，不将整个本地工作树一起提交。

## 包含

- VAE普通训练入口采用后验均值`z=mu`验证、固定目标beta选点、隔离验证CPU随机状态；训练仍随机重参数采样。它不是MC ELBO无偏估计；旧模型未因本次改动重新训练。
- 默认`evaluate_all`升级严格NW新颖性：全部train/valid/test参考，identity与双向coverage联合判断；报告有效分母、原始产出与参考指纹。历史v0.1显式保留，不回写旧结果。
- 生产入口统一受限checkpoint加载，已登记权重核对SHA256，不回退任意pickle；旧PyTorch版本告警，未知来源模型仍不应直接载入。
- 登记102个现有产物（含70个checkpoint）及17组已审阅的源码兼容哈希对；保存历史来源，不改实验旧哈希或原始权重。
- 关键回归测试和独立测试运行器。`repository_hygiene.py`作为产物登记器和测试的共同依赖必须一起提交；包含该工具不代表已经提交全仓库清理。

## 明确不包含

- 312个元数据/缓存文件的移除、`.gitignore`、`.gitattributes`。
- `.github/workflows/ci.yml`及CI依赖配置。
- 完整工程验收文档/记录、根目录与项目README的其他修改。
- 最终实践报告、配图、讨论文档、PDF、`rd/`和`rd.zip`。
- 任何科研FASTA、CSV、NPZ、checkpoint内容变更。

因此本提交本身**没有解决远端Windows检出阻断，也没有启用云端CI**。安全说明中提到的新版CI配置属于另一份尚待提交的本地工作。

## 精确提交方式

在仓库根目录、确认暂存区没有其他变更后：

```bash
git switch -c feature/gvpa-evaluation-hardening
git add --pathspec-from-file=gvpa-sequence-generation/docs/engineering_20261203/core_upload_manifest.txt
git diff --cached --stat
git diff --cached --name-status
```

检查暂存内容只来自这34个路径。不要使用`git add .`或`git add -A`，不要使用`git commit -a`。不要重新运行`inventory_artifacts.py --write`来掩盖校验失败。

在已配置依赖的可信环境中运行：

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/inventory_artifacts.py --load-checkpoints
PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_tests.py --suite all
git diff --cached --check
```

检查通过后正常commit/push到新分支，不直接修改远端main，不强推。由于尚未提交清理，无参数`repository_hygiene.py`会发现原main中的元数据，这是本次刻意排除的范围，不应把它当作已解决。
