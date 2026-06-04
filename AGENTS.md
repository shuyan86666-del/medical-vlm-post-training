# AGENTS.md

## 项目使命

本项目是一个简历级医学影像多模态后训练项目：

医学影像视觉语言模型后训练：基于 Qwen2.5-VL 的胸片 VQA SFT 与幻觉评测。

主线不是追公开 SOTA，而是做一个可复现、可解释、可面试复盘的医学 VLM 后训练闭环：

1. Qwen2.5-VL-3B-Instruct baseline。
2. Medical-CXR-VQA 数据审计。
3. 转换为 LLaMA-Factory 多模态 SFT 数据。
4. Qwen2.5-VL-3B LoRA SFT smoke。
5. Qwen2.5-VL-3B LoRA SFT 15k full。
6. base vs SFT 胸片 VQA 评测。
7. 医学视觉幻觉评测与 badcase 分析。
8. 可选 Qwen2.5-VL-7B scale-up 或小规模 image-grounded preference/DPO。

## 路径规则

不要混淆 Windows 本地路径、易嘉云/AutoDL 云端路径和 LLaMA-Factory 仓库路径。

本地 Windows 项目路径：

`C:\Users\Lenovo\Desktop\medical-vlm-cxr-vqa-post-training`

当前优先云平台：易嘉云。

建议易嘉云项目路径：

`/root/yijia-tmp/medical-vlm-cxr-vqa-post-training`

建议易嘉云 LLaMA-Factory 路径：

`/root/yijia-tmp/LLaMA-Factory`

建议易嘉云模型缓存路径：

`/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct`

建议易嘉云原始数据路径：

`/root/yijia-tmp/datasets/Medical-CXR-VQA`

建议易嘉云图像根目录：

`/root/yijia-tmp/datasets/Medical-CXR-VQA/images`

旧 AutoDL 项目路径：

`/root/autodl-tmp/medical-vlm-cxr-vqa-post-training`

旧 AutoDL LLaMA-Factory 路径：

`/root/autodl-tmp/LLaMA-Factory`

旧 AutoDL 模型缓存路径：

`/root/autodl-tmp/models/Qwen2.5-VL-3B-Instruct`

旧 AutoDL 原始数据路径：

`/root/autodl-tmp/datasets/Medical-CXR-VQA`

旧 AutoDL 图像根目录：

`/root/autodl-tmp/datasets/Medical-CXR-VQA/images`

所有脚本参数都应显式传入路径；不要在脚本里把 Windows 路径和 Linux 路径硬编码到同一个变量。

## 易嘉云环境策略

当前选择易嘉云 `pytorch-2.6.0, cuda-12.6, python-3.12` 官方镜像，适配 RTX 4090 48GB 和 LLaMA-Factory 当前 `main` 依赖。

建议单独创建 LLaMA-Factory 环境，不要污染系统 Python。smoke test 前必须检查：

- `nvidia-smi`
- `torch.cuda.is_available()`
- `transformers`
- `peft`
- `trl`
- `datasets`
- `qwen_vl_utils`
- `flash_attn`

`flash_attn` 如果安装困难，可以先记录为 unavailable；Day 1 不因此阻塞。

## 数据策略

主数据使用 Medical-CXR-VQA，约 78k 胸片 QA 对，适合胸片 VQA 微调和 held-out 评测。

第一阶段固定抽取：

- train: 15,000 条。
- held-out eval: 500 条。
- seed 固定并写入报告。
- 优先做 image-level split，避免同一张 image 同时进入 train 和 held-out。

审计必须先于训练。至少检查：

- rows / columns。
- question_type 分布。
- answer 长度分布。
- yes/no 比例。
- image path 可用率。
- 同一 image 的 QA 数量。
- train/eval split 建议。

所有 JSON/JSONL 读写必须显式使用 `encoding="utf-8"` 或 `encoding="utf-8-sig"`。

## 训练顺序

项目风格继承 `medical-llm-post-training`：先审计、再 smoke、再 full run、再评测、再 badcase。

推荐顺序：

1. 数据审计，不训练。
2. 100 条转换 smoke，确认 LLaMA-Factory 可读取。
3. Qwen2.5-VL-3B-Instruct baseline 生成 smoke。
4. Qwen2.5-VL-3B LoRA SFT smoke。
5. Qwen2.5-VL-3B LoRA SFT 15k full。
6. 固定 500 held-out eval。
7. 幻觉分析和 badcase 报告。
8. 可选 7B scale-up 或 DPO。

## 评估原则

评测集必须 held-out，训练集不能泄漏。优先固定 500 条 eval 样本，并在报告中记录 seed、image-level split 状态和数据版本。

基础指标：

- exact match。
- relaxed accuracy。
- yes/no accuracy。
- question_type grouped accuracy。

幻觉分析方向：

- 正常胸片被误判为异常。
- 常见 finding 被过度编造。
- 回答出现问题和图像均不支持的疾病、部位或检查结论。
- 不确定时是否能克制表达，而不是生成肯定诊断。
