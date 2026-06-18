# 简历与面试包装：医学影像 VLM 后训练项目

项目名：医学影像视觉语言模型后训练：基于 Qwen2.5-VL 的胸片 VQA SFT 与幻觉评测

## 1. 推荐简历标题

医学影像多模态大模型后训练与幻觉评测：基于 Qwen2.5-VL 的胸片 VQA LoRA SFT

## 2. 一句话项目定位

面向放射科规培医师训练和医疗 AI 标注质控场景，基于 Qwen2.5-VL-3B 构建胸片 VQA 后训练闭环，并引入 MIMIC-CXR 报告证据约束评估来分析医学幻觉和 badcase。

## 3. STAR 法则版本

### S：Situation 背景

放射科规培医师和医疗 AI 标注分析师在胸片教学、批量初筛和标注质控中，需要模型能稳定回答 view、presence、location、level 等结构化问题。但通用 VLM 容易输出长句、编造 finding，且只看 overall accuracy 容易掩盖左右错配、误报、漏报等医学风险。

### T：Task 任务

构建一个可复现的医学 VLM 后训练项目，完成从数据审计、LoRA SFT、固定 held-out eval，到幻觉/badcase 分析和报告证据约束评估的闭环。形成可解释、可复盘、适合简历展示的医学多模态后训练工程。

### A：Action 行动

主要行动：

- 数据审计：审计 Medical-CXR-VQA 78,124 条 QA，统计 question_type、answer length、yes/no 分布和 QA/image 分布。
- 防泄漏划分：构建 15,000 train / 500 held-out eval，采用 image-level split，确保 train/eval image overlap 为 0。
- 图像治理：根据 split 生成 required image manifest，仅抽取 4,238 张必需 MIMIC-CXR-JPG 图片，并校验 `available_rate = 1.0`。
- 模型训练：使用 LLaMA-Factory 对 Qwen2.5-VL-3B-Instruct 进行 LoRA SFT，完成 smoke、15k full、targeted replay 6k 和 presence-balanced 消融。
- 固定评测：在同一 500 held-out eval 上比较 base、15k、targeted 5k、targeted replay 6k、presence-balanced。
- 坏例分析：构建 exact / relaxed / yes-no / question_type grouped metrics、presence confusion、location component、abnormality multi-label 等评估脚本。
- 报告证据评估：解析 227,835 条 MIMIC-CXR 报告，用 `study_id` 对齐 500 eval，构建 report-grounded evaluation v2.2，判断 gold answer 和 model prediction 是否被报告支持。
- 结构化校验：使用 Chest ImaGenome `ViewPosition` 元数据按 `dicom_id` 校验 view 题。

### R：Result 结果

核心结果：

- Qwen2.5-VL-3B baseline relaxed accuracy：32.4%。
- 15k LoRA SFT relaxed accuracy：59.8%。
- targeted replay 6k relaxed accuracy：60.4%。
- yes/no accuracy 从 58.33% 提升到 84.21%。
- location relaxed accuracy 从 10.45% 提升到 29.85%。
- view 题在模型预测和 Chest ImaGenome metadata 校验上达到 100%。
- report-grounded v2.2 中，500 eval 报告覆盖率达到 100%。
- gold answer overall report support 为 64.90%，model prediction report support 为 38.63%，定位出 type、location、level 等高风险无证据预测。

最终模型选择：

- 主模型：targeted replay 6k。
- 强基线：15k full。
- 消融：presence-balanced replay 6k。

选择原因：

- presence-balanced relaxed accuracy 最高，但 false positive 回升。
- targeted replay 6k 更符合“降低误报、改善 presence/location、服务辅助阅片和标注质控”的用户案例。

## 4. 简历 bullet 版本

### 版本 A：推荐投递版

**医学影像多模态大模型后训练与幻觉评测：基于 Qwen2.5-VL 的胸片 VQA LoRA SFT**

面向放射科规培医师训练与医疗 AI 标注质控场景，构建胸片 VQA 后训练、评测和坏例分析闭环。

- 数据审计与防泄漏划分：审计 Medical-CXR-VQA 78,124 条胸片 QA，统计题型、答案长度、yes/no 比例和 QA/image 分布；构建 15,000 train / 500 held-out eval 的 image-level split，确保训练集与评测集图片无重叠。
- 多模态 LoRA SFT：基于 Qwen2.5-VL-3B-Instruct 和 LLaMA-Factory 完成数据格式转换、100 条 smoke test、15k full run 与 targeted replay 6k 定向增强，解决通用 VLM 输出冗长、医学问答格式不稳定的问题。
- 多维度评测体系：构建 exact / relaxed accuracy、yes/no accuracy、question_type 分组、presence 混淆矩阵、location 组件级评估和 abnormality 多标签评估脚本，在固定 500 held-out eval 上统一比较 baseline、15k SFT 和定向增强模型。
- 项目效果：将 500 held-out relaxed accuracy 从 32.4% 提升至 60.4%，yes/no accuracy 从 58.33% 提升至 84.21%，location accuracy 从 10.45% 提升至 29.85%；最终选择 targeted replay 6k 作为主模型以平衡准确率与误报控制。
- 医学证据校验与坏例分析：解析 227,835 条 MIMIC-CXR 放射报告并 100% 对齐 500 eval，设计基于放射报告的证据支持率评估，发现模型答案证据支持率 38.63%，低于标准答案 64.90%；结合 Chest ImaGenome ViewPosition 元数据校验 view 题，定位 type/location/level 等高风险无证据预测。

### 版本 A-短版：空间不足时使用

- 基于 Qwen2.5-VL-3B-Instruct 与 LLaMA-Factory 构建胸片 VQA 多模态后训练闭环，完成 Medical-CXR-VQA 78k 数据审计、15k/500 image-level split、LoRA SFT smoke/full run 和固定 held-out 评测。
- 构建 exact / relaxed accuracy、yes/no accuracy、题型分组、presence 混淆矩阵、location 组件级和 abnormality 多标签评估，将 relaxed accuracy 从 32.4% 提升至 60.4%，yes/no accuracy 从 58.33% 提升至 84.21%。
- 解析 227,835 条 MIMIC-CXR 放射报告并对齐 500 eval，设计基于报告证据的幻觉/坏例评估，发现模型答案证据支持率 38.63%，低于标准答案 64.90%，并用 Chest ImaGenome 元数据校验 view 题。

### 版本 B：偏算法工程

- 复用 LLaMA-Factory 多模态训练栈，对 Qwen2.5-VL-3B 进行医学胸片 VQA LoRA SFT，完成从数据审计、格式转换、训练 smoke、15k full run 到 targeted replay 消融的端到端工程。
- 构建固定 500 held-out eval 与多维评估脚本，覆盖 exact/relaxed accuracy、yes/no confusion、question_type grouped metrics、location component 和 abnormality multi-label F1。
- 引入 MIMIC-CXR 放射报告证据校验和 Chest ImaGenome ViewPosition 元数据校验，将模型评估从答案匹配扩展到医学证据支持与幻觉风险分析。

### 版本 C：偏数据科学 / 统计背景

- 对 Medical-CXR-VQA 78,124 条 QA 进行字段、类别分布、answer length、yes/no ratio、QA/image 分布和 image availability 审计，构建无图像泄漏的 15k train / 500 held-out split。
- 基于固定 held-out eval 进行多模型对照实验，比较 baseline、15k SFT、targeted replay 和 presence-balanced 消融，量化 accuracy、false positive、false negative 与 question_type 差异。
- 设计报告证据支持率指标，将 500 条 VQA 样本与 MIMIC-CXR 报告 100% 对齐，分析 gold answer 与 model prediction 的 evidence support gap，支撑医学 VLM 幻觉评估。

## 5. 面试讲法

### 30 秒版本

我做了一个医学影像多模态后训练项目，基于 Qwen2.5-VL-3B 和 LLaMA-Factory，在 Medical-CXR-VQA 上完成胸片 VQA LoRA SFT。项目不是只做训练，而是完整覆盖数据审计、image-level split、smoke、15k full、targeted replay 增强、固定 500 held-out eval 和 report-grounded 幻觉分析。最终 relaxed accuracy 从 32.4% 提升到 60.4%，yes/no accuracy 从 58.33% 到 84.21%，并且我用 MIMIC-CXR 原始报告对齐评测集，发现模型 prediction 的报告支持率只有 38.63%，明显低于 gold answer 的 64.90%，能定位 location/type/level 等医学风险坏例。

### 2 分钟版本

这个项目的动机是，我之前做过中文医疗文本后训练，但医疗场景还有大量图像和报告结合的问题，所以我选择胸片 VQA 做第二个项目。用户我定义为放射科规培医师和医疗 AI 标注分析师，重点不是临床替代诊断，而是教学训练、批量初筛和 badcase 质控。

我先审计了 Medical-CXR-VQA 的 78k QA，固定抽取 15k train 和 500 held-out eval，并做 image-level split，避免同一张图泄漏到训练和评测。图片没有下载完整 MIMIC-CXR-JPG，而是根据 split 精确抽取 4,238 张必需图片并校验完整性。

训练上我用 Qwen2.5-VL-3B-Instruct 和 LLaMA-Factory 做 LoRA SFT，先 smoke，再 15k full，然后根据 badcase 做 targeted replay 6k。结果在固定 500 eval 上，baseline relaxed accuracy 是 32.4%，15k 后到 59.8%，targeted replay 到 60.4%；yes/no accuracy 从 58.33% 到 84.21%。

更重要的是，我没有停在 accuracy。我解析了 227,835 条 MIMIC-CXR 报告，把 500 eval 通过 study_id 100% 对齐报告，设计 report-grounded evaluation v2.2，判断模型答案是否被 findings/impression 支持。最后发现 gold answer 的报告支持率是 64.90%，模型 prediction 只有 38.63%，尤其 type、location、level 风险更高。这说明项目不仅能训练模型，还能解释模型错在哪里、有没有医学证据支持。

## 6. 可写进项目亮点的数字

- 78,124：Medical-CXR-VQA QA 总量。
- 15,000：固定 SFT 训练样本数。
- 500：固定 held-out eval 样本数。
- 0：train/eval image overlap。
- 4,238：必需 MIMIC-CXR-JPG 图像数。
- 227,835：解析的 MIMIC-CXR 报告数。
- 32.4% -> 60.4%：relaxed accuracy 提升。
- 58.33% -> 84.21%：yes/no accuracy 提升。
- 10.45% -> 29.85%：location relaxed accuracy 提升。
- 100%：500 eval 报告覆盖率。
- 64.90% vs 38.63%：gold answer 与 model prediction 的 report-support gap。

## 7. 面试中可以主动强调的判断

不要说：

- “我的模型可以辅助临床诊断。”
- “模型已经能可靠识别病灶。”
- “我们解决了医学影像幻觉。”

更稳的说法：

- “这个项目定位为医学 VLM 后训练和评估闭环，不直接用于临床诊断。”
- “我把目标放在教学、标注质控和坏例分析，而不是替代放射科医生。”
- “我发现只看 VQA accuracy 不够，所以加入了报告证据约束评估，用来识别无证据预测和潜在幻觉。”
- “最终主模型不是 relaxed accuracy 最高的 presence-balanced，而是更符合误报控制和用户案例的 targeted replay 6k。”

## 8. 技术关键词

- Qwen2.5-VL
- LLaMA-Factory
- LoRA SFT
- Medical-CXR-VQA
- MIMIC-CXR-JPG
- MIMIC-CXR reports
- Chest ImaGenome
- Visual Question Answering
- Multimodal Post-Training
- Medical VLM Evaluation
- Hallucination Analysis
- Report-Grounded Evaluation
- Badcase Mining
- Image-Level Split
- Held-Out Evaluation
