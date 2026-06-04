# Data Strategy

## 主数据

Medical-CXR-VQA 是第一阶段主数据。它是胸片 VQA 数据，约 78k QA 对，适合做胸片问答微调和 held-out 评测。

第一阶段只从 Medical-CXR-VQA 中固定抽取：

- 15,000 条训练样本。
- 500 条 held-out eval。

这样能在 RTX 4090 48GB 上快速完成可复现 MVP，同时保留后续扩展空间。

## 可选参考数据

- VQA-RAD：小规模经典放射 VQA，可用于额外 sanity check 或跨数据泛化分析。
- RadFig-VQA：较大规模放射图像 VQA，可用于后续扩展训练或评测。

MVP 不混合多个数据源，避免数据格式、图像域和评测解释复杂化。

## 第一阶段划分原则

优先 image-level split，避免同一 image 同时进入 train 和 held-out。若数据没有稳定 image id，则使用 image path 或可推导的图像唯一键。

建议默认参数：

- `train_size=15000`
- `eval_size=500`
- `seed=42`

划分前先完成审计：

- 图像路径存在。
- question/answer 可读。
- question_type 分布可统计。
- answer 长度分布可统计。
- yes/no 比例可统计。
- 同一 image 的 QA 数量可统计。

## 字段兼容策略

Medical-CXR-VQA 的真实字段需要 Day 2 确认。脚本先按候选字段自动识别：

- question: `question`, `query`, `instruction`
- answer: `answer`, `response`, `output`
- image: `image`, `image_path`, `img`, `path`
- question_type: `question_type`, `type`, `category`

如果候选字段识别失败，脚本应输出 columns 并报错，让后续显式传入或修改字段映射。

## LLaMA-Factory 多模态格式原则

根据 LLaMA-Factory 数据准备文档，图像多模态数据需要额外 `images` 列，且图片数量必须和文本中的 `<image>` 标签数量严格匹配。

Day 1 暂定转换为 alpaca 风格：

```json
{
  "instruction": "<image>\nQuestion text",
  "input": "",
  "output": "Answer text",
  "images": ["/absolute/or/media_dir/relative/image.png"]
}
```

对应 `dataset_info.json` 需要类似：

```json
{
  "cxr_vqa_train": {
    "file_name": "cxr_vqa_train_llamafactory.json",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output",
      "images": "images"
    }
  }
}
```

Day 2 需要用 AutoDL 上实际安装的 LLaMA-Factory 版本最终确认字段和配置，尤其是 `dataset_dir`、`media_dir`、`template: qwen2_vl`、`image_max_pixels` 的兼容性。

## 防泄漏记录

每次 split 都必须记录：

- input 文件路径。
- image root。
- train output。
- eval output。
- seed。
- train/eval 目标数量。
- 实际数量。
- image-level split 是否成功。
- train/eval 重叠 image 数量。

报告写入 `reports/`，转换结果写入 `data_processed/`。

