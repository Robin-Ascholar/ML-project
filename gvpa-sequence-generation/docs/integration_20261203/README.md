# 2026-12-03 分支整合记录

本轮任务是拉取最新远端分支并集成到本地 `main`，不重新训练、不重算历史科研结果、不改变冻结数据或队友的选做实验。推送远端是独立步骤，不以本记录替代远端推送确认。

## 合入范围

远端主分支起点为 `e8fb5e3522ce1a917fa87719f633bbf06d1c53e8`，包含结项补强、条件生成及ProteInfer公开功能模型代理实验。

| 远端分支 | 拉取时提交 | 处理 |
| --- | --- | --- |
| `feature/gvpa-fidelity-scoring` | `571ba2e` | 合入独立fidelity评价器、汇总脚本及历史结果 |
| `Faithfulness_evaluate` | `26cc89f` | 合入faithfulness定义、评价入口和历史结果 |
| `yyq` | `5c57a26` | 合入独立新颖性与可选结构评价模块及3项测试 |
| `feature/gvpa-trusted-diversity` | `3ca87fa` | 合入RNS、Soft-QD、VAE正确性修复及受控实验闭环 |
| `diversity` | `bd9f160` | 已包含在可信多样性分支的提交历史中，一并合入 |
| `explains` | `9c1c197` | 已包含在可信多样性分支的提交历史中，一并合入 |
| `rq3-plm-embedding-analysis` | `6560f72` | 拉取时已是主分支祖先，无须重复合并 |

保留各分支及原始提交，不强推、不删除分支。备份分支保留了原本地main、拉取后的远端main和可信多样性分支起点。

## 冲突与兼容处理

- README合并保留两条实验线的入口，不用某个分支整体覆盖另一分支。各实验的原始FASTA、CSV、checkpoint、协议和结果保留原字节，不将不同口径拼成额外独立实验。
- VAE保留可信多样性分支的完整模型实现，默认`packed`，继续支持`legacy_padded`、潜变量干预及受控随机数。该文件与`3ca87fa`完全一致，原配对实验的源码哈希不变。
- VAE训练入口同时支持主分支的初始化checkpoint、KL预热和早停，以及`--encoder-mode`、`--checkpoint-selection`和防覆盖检查。普通入口沿用主分支的`best_valid`、weight decay=0默认；历史配对实验使用自己的冻结训练协议，不能只靠普通入口默认参数复现。
- VAE生成入口沿用主分支的经验长度默认约束，并按checkpoint记录识别编码模式；没有该字段的旧checkpoint标记为`legacy_padded`。保留旧权重，不把加载旧权重冒充修复后重训。
- 统一评价器保留profile、faithfulness及多样性扩展字段；最近训练序列采用全参考比对，不恢复旧分支按长度只取前20条的捷径。未扫描profile时faithfulness为空；HMMER报错或未产出tblout不会冒充合法的零命中结果。
- 新颖性分支中有一个指回本仓库旧提交、且没有`.gitmodules`的`ML-project` gitlink。本轮不将此自嵌套条目写入主分支；该分支的真正模块、文档、结果和提交历史均保留。
- 课程任务原文`ML任务.txt`保留原始CRLF，`.gitattributes`明确其换行和空白检查规则。课程原文的Pfam编号不作为实际扫描profile；项目使用冻结的PF00741。
- 主环境与RNS／受控实验依赖文件分别保留，建议隔离环境安装，不将两个环境的不同版本约束直接叠加。

## 历史结果的核验方式

修复后的当前VAE源码本来就不应等于旧实验所记录的源码哈希。旧实验核验器新增显式`--source-commit`：只对Python源码读取指定Git版本，数据和checkpoint仍严格检查当前文件。不传该选项时仍检查当前源码，不能绕过变更检测。没有修改历史哈希来迁就新代码。

从项目根目录执行以下命令，将核验写入本次整合的新文件，不覆盖历史`validation_results.json`：

```bash
python gvpa-sequence-generation/evaluation/validate_closure.py \
  --source-commit e8fb5e3522ce1a917fa87719f633bbf06d1c53e8 \
  --output gvpa-sequence-generation/docs/integration_20261203/closure_validation.json
```

完整重做旧训练应使用上述历史提交的独立工作树与记录环境；当前修复版训练必须选择新目录，不能覆盖历史结果。RNS、Soft-QD、VAE配对和`core_closure_v1`维持各自已有的源码与输入哈希检查。

## 验证入口

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s gvpa-sequence-generation/tests -v

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=gvpa-sequence-generation \
  python -m unittest discover -s gvpa-sequence-generation/novelty_evaluation/tests -v
```

新增的`test_branch_integration.py`覆盖跨分支VAE参数、带预训练初始化和KL预热的CPU训练、全参考比对、缺失profile、HMMER失败和显式历史源码核验。验证汇总见[validation.json](validation.json)，旧结项实验的核验详情见[closure_validation.json](closure_validation.json)。本轮不把单元测试或计算代理结果解释为蛋白功能验证。

本地未跟踪的讨论文档、PDF、`rd/`和`rd.zip`不加入合并提交，也不移动或覆盖。
