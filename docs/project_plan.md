# Project Plan

## 项目定位

项目名：医学影像视觉语言模型后训练：基于 Qwen2.5-VL 的胸片 VQA SFT 与幻觉评测。

这个项目承接项目 1 `medical-llm-post-training`。项目 1 已完成中文医疗文本 SFT/DPO，证明了医疗文本后训练、数据审计、偏好优化、评测和复盘能力。项目 2 补齐多模态医学影像方向：胸片图文问答、Qwen2.5-VL 多模态 SFT、base vs SFT 评测，以及医学视觉幻觉 badcase 分析。

目标不是做公开 SOTA，而是做可复现的医学 VLM 后训练闭环。面试叙事重点是：如何审计医学多模态数据、如何避免训练评测泄漏、如何用 LLaMA-Factory 快速落地 LoRA、如何做胸片 VQA 的稳定评测，以及如何分析正常片被幻觉成异常、常见 findings 被过度编造等医学 VLM 风险。

## 基座选择

首选 Qwen2.5-VL-3B-Instruct：

- 参数量适合 RTX 4090 48GB 做 LoRA smoke 和 15k full。
- Qwen2.5-VL 系列强调视觉识别、目标定位、文档解析和动态分辨率处理能力。
- LLaMA-Factory 已支持 Qwen2.5-VL / Qwen2-VL 类模板和多模态 SFT 数据。
- 后续可自然 scale 到 Qwen2.5-VL-7B-Instruct。

## 工程路线

1. Baseline：固定 held-out 500 条，对 Qwen2.5-VL-3B-Instruct 做胸片 VQA baseline。
2. Data audit：审计 Medical-CXR-VQA，确认字段、图像路径、question_type、answer、yes/no、image-level 分布。
3. Data conversion：转换为 LLaMA-Factory 多模态 SFT 格式。
4. Smoke SFT：先用小样本确认训练命令、显存、loss、保存和推理。
5. Full SFT：固定 15k train 做 LoRA SFT。
6. Evaluation：比较 base vs SFT 的 exact match、relaxed accuracy、yes/no accuracy、question_type grouped accuracy。
7. Hallucination：构建医学视觉幻觉 flag 和 badcase 表，特别关注正常片异常化、finding 编造、部位错配和过度肯定诊断。
8. Optional：Qwen2.5-VL-7B scale-up 或小规模 image-grounded preference/DPO。

## 阶段计划

### Day 1：初始化

- 建立目录结构和项目文档。
- 写 AutoDL runbook。
- 写数据策略。
- 写脚本骨架。
- 写 LLaMA-Factory 配置占位。

### Day 2：数据审计和格式确认

- 下载或读取 Medical-CXR-VQA。
- 跑审计报告。
- 确认图像字段和图片路径。
- 完成 LLaMA-Factory 转换脚本。
- 准备 baseline eval smoke。
- 确认 Qwen2.5-VL-3B 能加载和生成。

### Day 3：smoke 训练

- 100 到 500 条训练样本 smoke。
- 记录显存、吞吐、loss、保存目录和推理样例。
- 修正数据格式和训练配置。

### Day 4-5：15k full SFT

- 固定 15k train。
- 固定 500 held-out eval。
- 产出训练日志、loss 曲线、模型 adapter、eval 输出。

### Day 6：评测和幻觉分析

- base vs SFT 指标对比。
- question_type 分组分析。
- yes/no 分析。
- 幻觉 badcase 表。
- 面试复盘材料。

## 参考方向

- LLaMA-Factory：复用多模态 SFT 工程能力。
- Qwen2.5-VL Technical Report：作为 Qwen2.5-VL 基座选择依据。
- NVIDIA Qwen2.5-VL finetuning docs：医学 VQA 微调工程路线参考。
- medfm-flare/FLARE25-QWen2.5VL：医学图像 Qwen2.5-VL QLoRA baseline 参考。
- HalluCXR：胸片 VLM 幻觉 benchmark 和分析角度参考。
- MedLVR：可靠医学 VQA 推理方向，MVP 阶段不复现复杂 RL。
- Medical-CXR-VQA、RadFig-VQA：数据来源。

