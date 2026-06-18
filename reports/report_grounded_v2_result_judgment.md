# Report-Grounded V2.2 Result Judgment

更新时间：2026-06-06

## 输入结果

本轮比较了：

- `targeted replay 6k`
- `presence-balanced replay 6k`

并额外用 Chest ImaGenome `ViewPosition` 元数据校验 view 题。

## 最终关键结论

`targeted replay 6k` 仍然更适合作为当前项目主模型。

最终使用 `report_grounded_v2.2` 指标：

| 维度 | Gold support | Prediction support | Gap |
|---|---:|---:|---:|
| Overall | 0.6490 | 0.3863 | 0.2627 |
| Abnormality | 0.5970 | 0.3284 | 0.2686 |
| Level | 0.7544 | 0.4615 | 0.2929 |
| Location | 0.6333 | 0.2759 | 0.3574 |
| Presence | 0.5735 | 0.4926 | 0.0809 |
| Type | 0.8718 | 0.1538 | 0.7180 |

presence-balanced 更适合作为“召回导向/异常发现消融”，不建议替代 targeted replay 6k 作为最终主模型。

## 用户案例对应

对放射科规培医师和医疗 AI 标注分析师来说，最有价值的不是纯 overall accuracy，而是：

- 回答是否短标签化。
- 是否减少通用 VLM 的长句编造。
- presence 的 false positive 是否降低。
- location / level 错误能否被报告证据定位出来。
- badcase 能否按“报告支持 / 报告不支持 / 标注噪声”分桶。

当前结果已经支持这个叙事：项目不只是训练模型，还构建了 report-grounded badcase 分析闭环。

## Chest ImaGenome View 校验

`cxr-record-list_view.csv` 覆盖 view 题对应 dicom_id：

- metadata coverage：1.0
- scored view rows：35
- VQA answer matches metadata：1.0
- model prediction matches metadata：1.0

这说明 view 题在当前评估上基本已经解决，可作为稳定能力点，不是后续优化重点。

## 评估脚本演进

v2 脚本发现了有效现象，但也暴露了两个问题：

- `No other relevant change` 这类否定短语会误伤前文 asserted finding。
- `complete interval resolution of small pneumothorax` 可能被误当成当前 small pneumothorax 的 level 证据。

已在 `scripts/report_grounded_vqa_analysis.py` 中升级为 v2.2：

- 否定识别改成句内 finding 前文判断。
- location / level 优先使用未否定的 finding 句子。
- abnormality / type 同时输出 `any_supported` 和 strict `all_supported`。
- 如果 finding 只出现在 negated / resolved 语境里，不再回退全文寻找 level / location 证据。

最终报告使用 v2.2 指标。
