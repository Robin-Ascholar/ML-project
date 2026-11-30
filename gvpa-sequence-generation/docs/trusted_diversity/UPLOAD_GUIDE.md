# 可信多样性工作：新分支手动上传指南

整理日期：2026-11-30。以下 Git 操作由你手动执行；整理过程中没有替你建分支、暂存、提交、合并或推送。

## 1. 当前状态与分支方案

- 当前本地分支：`diversity`，HEAD 为 `bd9f160`。
- 仓库：`https://github.com/Robin-Ascholar/ML-project.git`，远端名 `origin`。
- 建议新分支：`feature/gvpa-trusted-diversity`。
- 当前 `diversity` 与已保存的 `origin/main` 有分叉，不直接切换到 main，不自动 pull、合并或 rebase。
- 新分支从当前 `diversity` 创建，会继承原有多样性工作及其历史。本次新增提交则严格按清单包含两项优化及成果说明。

**这个方案是“在自己的多样性工作上新建成果分支”，不是“从最新 main 创建只包含本次新增工作的干净分支”。** 如果之后需要只向 main 合并这次新增提交，可由组内评审后将该提交 cherry-pick 到基于 main 的分支；不要把一次 push 当成已经合并 main。

## 2. 上传与不上传的范围

纳入本次提交：

- 7 个新增评价／选择 Python 模块。
- 2 个独立依赖文件、2 个测试文件。
- RNS 与 Soft-QD 两个完整结果目录，包括 NPZ、逐序列 CSV、FASTA、SVG/PNG、报告和元数据，约 10 MB。
- 根目录与项目目录 README、当前成果说明、上传清单及 `.gitignore`。

不纳入，保留本地：

- `rd/`、`rd.zip`。
- 根目录原有中期讲解稿、创新方案、审核意见及其 PDF。这些是历史讨论材料，可能有过期表述；已用本次成果导航替代它们作为新分支的阅读入口。
- 新生成的 `__pycache__`、Python 环境、模型权重或下载缓存。

`.gitignore` 不删除任何文件，也不会自动取消仓库原来已经跟踪的缓存文件。本次不清理旧历史。

**不要使用 `git add .` 或 `git add -A`。** 已提供根目录相对路径清单 `upload_manifest.txt`；命令必须在仓库根目录运行。

## 3. 手动执行步骤

请逐段执行，确认没有报错再进行下一步。若某步失败，不要继续执行后续提交或推送。

### 第一步：进入仓库并检查

```bash
cd /home/Zepi/ML-project
git status --short
git branch --show-current
git diff --cached --name-only
```

预期当前分支是 `diversity`，最后一条没有输出。若暂存区已有其他文件，先核对归属，不要直接混在本次提交中，也不要不加确认地取消暂存或删除文件。

建议更新远端跟踪信息；这不会合并代码到当前工作区：

```bash
git fetch origin
git cat-file -t 968be848330b05ce9f993697de2f045577048287
```

最后一条应输出 `commit`。该 SHA 是实验的冻结输入版本，即使 main 后续更新也不要改成新 SHA 冒充重跑结果。

### 第二步：创建新分支

```bash
git switch -c feature/gvpa-trusted-diversity
git branch --show-current
```

预期输出新分支名。未提交文件会保留在工作区，不需要 stash。若同名分支已存在，不要用 `-C` 强制覆盖；先检查它是不是以前创建的分支。

### 第三步：运行测试

当前工作区已经验证可用的 Python：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/simpleedu/miniconda3/envs/linearrag/bin/python \
  -m unittest discover -s gvpa-sequence-generation/tests -v
```

预期为 `Ran 69 tests` 和 `OK`，没有跳过的测试。若你使用自己的兼容 Python 环境，将绝对 Python 路径替换为对应 `python`；检查已安装 NumPy。此检查不需要重训、GPU 或 ESM2 权重。

### 第四步：预览上传清单

```bash
git add --dry-run --pathspec-from-file=gvpa-sequence-generation/docs/trusted_diversity/upload_manifest.txt
```

这是预览，不会真正暂存。检查只列出本次两项优化及成果文件，没有 `rd`、历史 PDF、环境目录或模型权重。

### 第五步：按清单暂存并复核

```bash
git add --pathspec-from-file=gvpa-sequence-generation/docs/trusted_diversity/upload_manifest.txt
git diff --cached --stat
git diff --cached --name-only
git diff --cached --check
```

最后一条正常时没有输出。检查无误再提交。未纳入的本地文件仍可能在 `git status` 显示 `??`，这是刻意保留，不是上传失败。

### 第六步：提交

```bash
git commit -m "feat: add GvpA RNS audit and reliability-aware Soft-QD selection"
git log -1 --oneline
```

如果提示缺少 Git 作者身份，按你自己的真实姓名与邮箱设置当前仓库的 `user.name` 和 `user.email`，不要直接使用别人的身份或随意修改全局配置。

### 第七步：推送新分支

```bash
git push -u origin feature/gvpa-trusted-diversity
git status --short --branch
```

不使用 `--force`。如果提示权限或认证失败，使用你自己的 GitHub 认证处理，不把 token 写进仓库、代码或命令示例。

成功后查看：

[GitHub 新分支](https://github.com/Robin-Ascholar/ML-project/tree/feature/gvpa-trusted-diversity)

## 4. 推送后检查

1. 根 README 能点击进入“可信多样性探索”成果导航。
2. RNS / Soft-QD 报告与图表能够打开。
3. `selected/all_seeds/soft_qd_reliable_pool.fasta` 存在且包含 50 条序列。
4. 上传文件不含压缩包、个人环境或模型权重。
5. 分支页出现新提交；这只代表分支上传成功，不代表已合并到 main。

如果下一步发起 PR，先看差异与冲突：本分支继承了旧 diversity 历史，PR 可能展示此前未合并的多样性工作。不确认内容前，不直接 merge，也不覆盖 main。

## 5. 可复制的提交／PR 说明

```text
标题：GvpA 可信多样性探索：RNS 压力测试与 Soft-QD 候选集合选择

本次提交：
- 增加 GvpA 局部 RNS 评价、配对扰动压力测试与冻结参照评分入口。
- 增加固定候选池 Soft-QD 选择、可靠性加权双参考探索及新评分候选选择入口。
- 保存逐序列结果、敏感性分析、消融、图表与候选 FASTA。
- 增加成果导航、依赖和测试；69 项测试通过。

主要结果：
- RNS 能补充诊断 profile 难以表达的扰动，但没有全面优于现有距离。
- 相比质量排序，双参考方案编辑多样性相对提高 26.3%，留出平滑覆盖相对提高 25.2%，质量代理由 1.0000 降至 0.9814。
- 保留新颖性未同步改善等负面结果。

边界：
- 来源冻结为 968be848330b05ce9f993697de2f045577048287。
- 是局部 RNS 与离散候选选择适配，不是完整原文复现。
- 没有重训生成器，没有验证真实组装功能。
- 本分支继承原 diversity 历史；合并前请检查完整 diff。
```
