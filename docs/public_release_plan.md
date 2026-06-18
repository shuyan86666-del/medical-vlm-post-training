# Public Release Plan

本文档说明本项目如何做“半公开”：让 GitHub 项目可信、可复盘，同时不泄露受限医学数据、原始报告、模型权重或逐样本敏感内容。

## 1. 发布目标

目标不是把全部训练资产开源，而是公开一个可审阅的工程与实验闭环：

- 数据审计方法。
- LLaMA-Factory 多模态 SFT 配置。
- LoRA SFT 训练与继续训练策略。
- 固定 held-out eval 的聚合指标。
- badcase 和报告证据评估方法。
- 脱敏静态 demo。

公开后，面试官或 reviewer 应该能判断：

1. 项目不是只写简历概念，而是有完整脚本和结果。
2. 数据划分、训练、评测、badcase 分析是连贯的。
3. 医学数据授权边界被认真处理。

## 2. 可以公开的内容

建议公开：

- `README.md`
- `AGENTS.md`
- `configs/*.yaml`
- `scripts/*.py`
- `docs/*.md`
- `demo/index.html`
- 聚合型 `reports/*.md`
- 不含逐样本报告文本的聚合 metrics JSON

适合公开的结果类型：

- overall metrics；
- question-type grouped metrics；
- presence TP/TN/FP/FN；
- location component aggregate metrics；
- abnormality multi-label aggregate metrics；
- report-grounded support rate aggregate table；
- 经过改写的、合成的、脱敏 badcase 示例。

## 3. 不应公开的内容

不要公开：

- MIMIC-CXR-JPG 原始图片；
- MIMIC-CXR 报告原文；
- Chest ImaGenome 原始 archive；
- Medical-CXR-VQA 完整 train/eval JSONL；
- 逐样本模型输出 JSONL；
- 带 `report_findings`、`report_impression`、`contexts` 的 report-grounded cases；
- 模型权重和 LoRA adapter 权重；
- 服务器环境里的 token、缓存、下载日志中可能出现的私有路径或凭证。

当前 `.gitignore` 已经屏蔽：

```text
data_raw/*
data_processed/*
experiments/*
private_artifacts/
*.safetensors
*.bin
*.pt
*.pth
*.tar.gz
*.zip
*.7z
reports/*outputs*.jsonl
reports/*cases*.jsonl
reports/*badcase*.json
reports/*report_grounded*.json
reports/*alignment*.json
```

## 4. 推荐 GitHub 形态

### 方案 A：一个私有仓库 + 一个公开仓库

私有仓库保存完整工程痕迹和从服务器下载的私有报告。

公开仓库只保留：

- 代码；
- 配置；
- runbook；
- 聚合报告；
- 静态 demo。

这是最稳妥的方案。

### 方案 B：一个仓库，默认 private，面试时临时开权限

适合短期面试展示，但如果仓库里有私有 artifacts，必须先审查 `.gitignore` 和 `git status`。

### 方案 C：公开仓库 + 私有 Release/Drive 链接

不推荐把医学数据或 adapter 权重放公开 release。即使是 adapter，也可能隐含训练数据风险，并且与 Qwen/MIMIC 数据许可相关。

## 5. Demo 发布方式

当前 demo 是静态 HTML：

```text
demo/index.html
```

推荐方式：

1. GitHub repo 设置 Pages。
2. Source 选择 `main` 分支。
3. Folder 可选择 `/root`，然后访问 `/demo/`。

这个 demo 是隐私保护版本：

- 不做真实在线推理；
- 不加载真实胸片；
- 不显示 MIMIC 报告原文；
- 只展示聚合指标和合成示例。

如果以后要做真实模型 demo，建议部署为 private demo：

- 需要登录访问；
- 只使用自有或公开授权样例图；
- 明确标注非临床用途；
- 不保留用户上传图像；
- 不输出诊断结论，只输出研究型 VQA 结果。

## 6. 发布前检查清单

执行：

```bash
git status --short --ignored
```

确认：

- `data_raw/`、`data_processed/`、`experiments/` 只显示 ignored 或 `.gitkeep`；
- `private_artifacts/` 被 ignored；
- `reports_for_github_private.tar.gz` 被 ignored；
- 没有 `*.safetensors`、`*.bin`、`*.pt`、`*.pth`；
- 没有 `*_outputs.jsonl`、`*_cases.jsonl`；
- 没有包含原始报告片段的 JSON。

公开前建议再搜索：

```bash
rg -n "report_findings|report_impression|patient|dicom|token|HF_TOKEN|api_key|Authorization" .
```

如果命中的是脚本字段名可以保留；如果命中的是真实逐样本数据或凭证，需要移除。

