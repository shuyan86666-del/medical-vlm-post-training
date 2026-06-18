# 医学影像 VLM 后训练与评测项目总结 v1

项目名：医学影像视觉语言模型后训练：基于 Qwen2.5-VL 的胸片 VQA SFT 与幻觉评测

本文是入门者友好版本。目标是让不了解医学多模态大模型的人，也能看懂这个项目为什么做、怎么做、做出了什么结果。

## 1. 一句话总结

本项目基于 Qwen2.5-VL-3B-Instruct，在胸片 VQA 数据上完成了从数据审计、LoRA 微调、固定 held-out 评测，到报告证据约束 badcase 分析的完整医学视觉语言模型后训练闭环。

最终主模型选择 `targeted replay 6k`：

- VQA relaxed accuracy 从 baseline 的 32.4% 提升到 60.4%。
- yes/no accuracy 从 58.33% 提升到 84.21%。
- location relaxed accuracy 从 10.45% 提升到 29.85%。
- 在 500 条 held-out eval 上实现 100% MIMIC-CXR 报告对齐，并构建 report-grounded 幻觉/坏例分析。

## 2. 这个项目解决什么问题

项目用户不是直接面向患者，也不是替代医生诊断，而是面向两个更合理的训练和质控场景：

1. 放射科规培医师：用于胸片结构化问答练习，重点是 view、presence 和常见异常识别。
2. 医疗 AI 标注分析师：用于批量发现模型坏例、幻觉、标注不一致和报告证据不支持的预测。

现存痛点：

- 通用视觉语言模型容易回答很长、容易编造 finding。
- 只看 overall accuracy 会掩盖左右错配、误报、漏报等医学风险。
- 医学 VQA 数据里可能存在报告时序、标注粒度、同义词不一致等问题，需要更细的评估。

## 3. 关键术语

- VLM：Vision-Language Model，视觉语言模型。能同时处理图像和文本的大模型，比如看胸片并回答问题。
- VQA：Visual Question Answering，视觉问答。输入一张图和一个问题，模型输出答案。
- CXR：Chest X-Ray，胸部 X 光片，也就是胸片。
- SFT：Supervised Fine-Tuning，监督微调。用标准答案训练模型，让模型学会某类任务的回答方式。
- LoRA：Low-Rank Adaptation，低秩适配。只训练少量适配参数，不全量更新大模型，省显存、训练快。
- Baseline：基线模型。没有在本项目数据上训练过的原始模型，用来做对照。
- Held-out eval：留出评测集。训练时不能见到，用来检查模型是否真的泛化。
- Image-level split：按图片划分训练/评测。避免同一张图的不同 QA 同时出现在训练集和评测集。
- Hallucination：幻觉。模型生成图像或报告中没有支持的 finding、位置或结论。
- Badcase：坏例。模型答错、误报、漏报、左右错配、报告证据不支持等样本。
- Report-grounded evaluation：报告证据约束评估。用放射报告 findings / impression 检查模型答案是否有医学文本证据。

## 4. 数据与资源

主数据：

- Medical-CXR-VQA：约 78,124 条胸片 QA。
- 字段包括：`subject_id`、`study_id`、`dicom_id`、`path`、`question`、`question_type`、`answer`。

图像数据：

- MIMIC-CXR-JPG 中与本项目 split 对应的图片子集。
- 本项目没有下载完整 570GB，而是根据 train/eval split 抽取必需图片。

辅助证据数据：

- `mimic-cxr-reports.zip`：原始放射报告，用于 report-grounded badcase 分析。
- `chest-imagenome-dataset-1.0.0.zip`：包含 `ViewPosition` 等结构化信息，用于 view 题元数据校验。

硬件与框架：

- 易嘉云 RTX 4090 48GB。
- Qwen2.5-VL-3B-Instruct。
- LLaMA-Factory 多模态 LoRA SFT。

## 5. 项目流程

### 5.1 数据审计

原因：

医学数据不能直接拿来训练。先审计可以发现字段缺失、图像路径不可用、类型分布不均和数据泄漏风险。

过程：

- 检查 78,124 条 QA 的字段。
- 统计 question_type 分布。
- 统计 answer 长度、yes/no 比例。
- 统计每张图对应多少 QA。
- 检查图像路径是否存在。

结果：

- 共 21,363 张唯一图，平均每图 3.66 个 QA。
- question_type 包括 presence、abnormality、level、location、view、type。
- 训练前确定必须做 image-level split，避免同图泄漏。

### 5.2 固定训练集与评测集

原因：

如果训练和评测混在一起，指标会虚高。固定 split 也方便后续不同模型公平比较。

过程：

- 从 Medical-CXR-VQA 中抽取 15,000 条训练样本。
- 固定 500 条 held-out eval。
- 保证 train/eval image overlap 为 0。
- 根据 split 生成 required image manifest，只抽取需要的 MIMIC-CXR-JPG 图片。

结果：

- train：15,000 条。
- eval：500 条。
- 必需唯一图像：4,238 张。
- 上传后图片校验：`available_rate = 1.0`，`missing_images = 0`。

### 5.3 Baseline 评测

原因：

先测原始 Qwen2.5-VL-3B-Instruct，才能知道微调是否真的带来收益。

过程：

- 加载 Qwen2.5-VL-3B-Instruct。
- 在同一个 500 held-out eval 上生成答案。
- 计算 exact match、relaxed accuracy、yes/no accuracy、question_type 分组指标。

结果：

| 模型 | Exact | Relaxed | Yes/No |
|---|---:|---:|---:|
| Base Qwen2.5-VL-3B | 0.280 | 0.324 | 0.5833 |

baseline 的主要问题：

- 经常输出长句或解释性文本。
- presence 判断不稳定。
- location、level、type 明显较弱。

### 5.4 LoRA SFT smoke

原因：

医学多模态训练很容易因为格式、图片路径、显存或依赖出错。先做 100 条 smoke，可以低成本验证全链路。

过程：

- 转换 LLaMA-Factory Qwen2.5-VL 多模态格式。
- 先跑 100 条训练 smoke。
- 再加载 adapter 对少量 eval 生成，确认 adapter 可用。

结果：

- 100 条 smoke 约 5 分钟内完成。
- adapter 可加载并能生成短标签式答案。
- 训练链路可进入 15k full。

### 5.5 15k LoRA SFT full

原因：

15k 是第一阶段主训练集，目标不是冲 SOTA，而是建立稳定医学 VQA 后训练基线。

过程：

- 使用 Qwen2.5-VL-3B-Instruct。
- LLaMA-Factory LoRA SFT。
- 训练 15,000 条样本。
- 在固定 500 held-out eval 上评估。

结果：

| 模型 | Exact | Relaxed | Yes/No |
|---|---:|---:|---:|
| Base Qwen2.5-VL-3B | 0.280 | 0.324 | 0.5833 |
| LoRA SFT 15k | 0.564 | 0.598 | 0.8333 |

主要提升：

- 模型学会了短标签回答。
- view 基本解决。
- presence 大幅提升。
- location、level、type 仍然有明显空间。

### 5.6 定向增强

原因：

15k full 虽然整体提升明显，但 location、type、level 和 false positive 仍然是风险点。继续盲目训练不一定有效，需要按 badcase 定向增强。

过程：

做了三组消融：

1. targeted 5k continued：从 15k adapter 继续训练 location/type/level 和 negative presence。
2. targeted replay 6k：加入 general replay，避免继续训练过度遗忘。
3. presence-balanced replay 6k：平衡 presence 正负样本，提高 abnormality/recall 方向。

结果：

| 模型 | Exact | Relaxed | Yes/No |
|---|---:|---:|---:|
| LoRA SFT 15k | 0.564 | 0.598 | 0.8333 |
| Targeted 5k continued | 0.556 | 0.590 | 0.8333 |
| Targeted replay 6k | 0.576 | 0.604 | 0.8421 |
| Presence-balanced replay 6k | 0.576 | 0.612 | 0.8333 |

最终选择：

- 主模型：targeted replay 6k。
- 原因：它在 yes/no、presence、location 和 false positive 控制上更符合用户案例。
- presence-balanced relaxed 最高，但 false positive 回升，更适合作为召回导向消融。

### 5.7 固定 500 held-out 模型对比

关键结果：

| 指标 | Base | 15k | Targeted replay 6k |
|---|---:|---:|---:|
| Exact | 0.280 | 0.564 | 0.576 |
| Relaxed | 0.324 | 0.598 | 0.604 |
| Yes/No | 0.5833 | 0.8333 | 0.8421 |
| View relaxed | 0.3387 | 1.0000 | 1.0000 |
| Presence relaxed | 0.6978 | 0.8345 | 0.8633 |
| Location relaxed | 0.1045 | 0.2687 | 0.2985 |
| Level relaxed | 0.0139 | 0.4583 | 0.4306 |
| Abnormality relaxed | 0.2975 | 0.5207 | 0.5124 |
| Type relaxed | 0.0000 | 0.1795 | 0.1795 |

解释：

- overall 指标明显提升，说明 SFT 有效。
- view、presence 比较稳定。
- location 虽然提升，但仍然低，说明左右/区域定位是核心难点。
- type 和 level 仍然是后续优化方向。

### 5.8 报告证据约束评估

原因：

医学场景不能只看答案字符串是否相同。一个模型可能答对格式，却编造报告中没有的 finding。反过来，有些 VQA gold answer 也可能和报告时序不一致。因此需要 report-grounded evaluation。

过程：

- 从 `mimic-cxr-reports.zip` 构建 227,835 条报告索引。
- 用 `study_id` 对齐 500 held-out eval。
- 对 answer 和 prediction 分别判断是否被报告支持。
- v2.2 评估支持：
  - presence 否定识别，例如 `no pneumothorax`。
  - location 拆成 side / region 组件。
  - level 判断 severity，例如 mild、moderate、large。
  - abnormality/type 做医学 finding 同义词匹配。

结果：

| 维度 | Gold support | Prediction support | Gap |
|---|---:|---:|---:|
| Overall | 0.6490 | 0.3863 | 0.2627 |
| Abnormality | 0.5970 | 0.3284 | 0.2686 |
| Level | 0.7544 | 0.4615 | 0.2929 |
| Location | 0.6333 | 0.2759 | 0.3574 |
| Presence | 0.5735 | 0.4926 | 0.0809 |
| Type | 0.8718 | 0.1538 | 0.7180 |

解释：

- 500 条 eval 的报告覆盖率为 100%。
- gold answer 的报告支持率显著高于模型 prediction。
- 模型最容易在 type、location、level 上产生无报告证据支持的预测。
- 这说明项目不仅训练模型，还能定位医学 VLM 的证据缺口和潜在幻觉风险。

### 5.9 Chest ImaGenome view 校验

原因：

view 题可以用结构化元数据校验，而不只靠 VQA answer。

过程：

- 使用 Chest ImaGenome 中的 `utils/cxr-record-list_view.csv`。
- 按 `dicom_id` 对齐 ViewPosition。
- 校验 view 题 prediction 是否符合元数据。

结果：

- metadata coverage：1.0。
- scored view rows：35。
- VQA answer matches metadata：1.0。
- model prediction matches metadata：1.0。

解释：

view 能力已经比较稳定，不是后续主要风险点。

## 6. 最终项目结论

本项目完成了一个可复现的医学影像多模态后训练闭环：

1. 数据审计：确认 Medical-CXR-VQA 字段、分布、图像路径和 split。
2. 训练闭环：完成 baseline、smoke、15k full、targeted replay 消融。
3. 固定评测：所有模型都在同一个 500 held-out eval 上比较。
4. 幻觉分析：从普通 accuracy 扩展到 report-grounded evidence support。
5. 用户导向：最终主模型选择不是只看最高 relaxed accuracy，而是结合 false positive、location、presence 和报告证据支持。

最适合简历表达的一句话：

> 基于 Qwen2.5-VL-3B 和 LLaMA-Factory 构建胸片 VQA 后训练闭环，在 Medical-CXR-VQA 15k SFT 与 targeted replay 6k 增强后，将 500 held-out relaxed accuracy 从 32.4% 提升到 60.4%，yes/no accuracy 从 58.33% 提升到 84.21%，并引入 MIMIC-CXR 报告证据约束评估，定位 location/type/level 等医学幻觉风险。

## 7. 局限性

- 本项目不能用于临床诊断，只适合科研、教学和模型评估。
- 训练集规模为 15k，不是完整医学 VLM SOTA 训练。
- report-grounded evaluation 是规则驱动，仍可能受同义词、时序描述和报告省略影响。
- location/type/level 仍明显困难，需要更强的结构化标注、grounding 或 preference 数据。

## 8. 下一步可扩展方向

优先级从高到低：

1. 做最终报告和面试复盘材料。
2. 建立 badcase gallery，把典型左右错配、误报、漏报和报告证据反驳样本可视化。
3. 用 Chest ImaGenome RDF 进一步做 structure-grounded location / finding 评估。
4. 尝试 Qwen2.5-VL-7B scale-up。
5. 小规模 image-grounded preference / DPO，但不建议作为当前 MVP 主线。

