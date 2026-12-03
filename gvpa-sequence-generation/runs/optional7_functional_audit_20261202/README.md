# 选做7功能预测接入准备

状态：**原指定的 GV01-02／GV01-03 模型尚未取得，不能算按原模型完成选做7。** 已用真实训练过的公开 ProteInfer 模型另做[代理实验](../optional7_proteinfer_20261203/README.md)；下述匿名输入和接入规则仍适用于将来取得原指定模型时的独立验证。仓库中可见DeepLoc2接口是Mock疏水比例规则，不能替代该模型。原题选做最多2项，已有5和6时本项可作为补充。

## 已导出的输入

`predictor_input.fasta` 为3,065条匿名序列，不含模型或条件标签。组成：真实165条、统计baseline200条、LSTM/VAE/GAN各3训练seed共900条、增强条件组1,800条。映射和来源哈希见 `sequence_mapping.csv`、`status.json`。重复序列按原始采样保留，但预测应保持一致。

把匿名FASTA交给有可靠标签和验证说明的功能模型推理；不要把映射中的组别当输入特征，不训练只区分GvpA家族与随机序列的分类器来冒充功能预测。

## 返回格式

CSV字段严格为 `sequence_id,sequence_sha256,prob_target`，其中序列SHA可从 `prediction_request.csv` 对应。`prob_target` 必须是真实模型的目标功能概率，范围0到1；按固定阈值比较预测分布，不是实际功能成功率。

复制 `predictor_metadata_template.json` 为实际模型的说明，填写模型ID与文件哈希、目标与标签、训练来源、验证指标、数据重叠、OOD验证说明。确实未做OOD评估时应写明“未做”，不能填假结果。模板本身不是有效模型来源证明。

取得真实预测后，在项目目录执行：

```bash
python evaluation/functional_prediction_bridge.py summarize \
  --bundle runs/optional7_functional_audit_20261202 \
  --predictions /path/to/genuine_predictions.csv \
  --metadata /path/to/actual_predictor_metadata.json
```

接入工具验证完整性、唯一ID、序列哈希、概率、同序列的一致性和必要来源声明。它不执行不可信模型，不保证外部声明真实，不把预测分数转换成真实功能结论。

成功导入后输出 `functional_distribution_per_run.csv`；训练seed和采样seed分开，不将重复采样作为独立重训。`optional7_complete`仍须结合目标相关性、验证与OOD可靠性人工审核，不能仅因为生成CSV就宣称完成。

重建匿名输入可以运行 `python evaluation/functional_prediction_bridge.py prepare --output /new/output/path`。当前没有 `predictions.csv`，没有功能分布结果图，也没有编造功能标签。
