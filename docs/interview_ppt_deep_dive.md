# Qwen2.5-VL 胸片 VQA LoRA SFT 项目：按数据、方法、测试三部分梳理

本文用于准备大厂大模型算法实习面试。这里不按“第几页 PPT”讲，而是按面试官最容易追问的三条线组织：

1. **数据**：数据从哪里来，怎么切分，哪些样本进入每轮训练，是否泄漏。
2. **方法**：为什么这样训练，adapter 如何继续训练，每轮实验到底改了什么。
3. **测试**：500 held-out eval 是什么，指标怎么计算，结果如何解释，错误输出在哪里看。

---

## 一、数据

### 1. 原始数据是什么

主数据是 **Medical-CXR-VQA**，它本身不是图片文件夹，而是胸片问答标注表。

审计结果：

| 项目 | 结果 |
|---|---:|
| QA 总行数 | 78,124 |
| 唯一图像数 | 21,363 |
| 平均每图 QA 数 | 3.66 |
| 题型 | presence、abnormality、level、location、view、type |

字段包括：

- `path`：指向 MIMIC-CXR-JPG 中对应胸片图片。
- `question`：问题。
- `answer`：短答案标签。
- `question_type`：六类问题之一。
- `subject_id`、`study_id`、`dicom_id`：用于对齐病人、检查和图像。

因此，Medical-CXR-VQA 和 MIMIC-CXR-JPG 的关系是：

> Medical-CXR-VQA 提供“问答标注”，MIMIC-CXR-JPG 提供这些问答对应的胸片图片。

本项目没有下载完整 570GB 图像库，而是根据训练/评测 split 生成图片清单，只抽取项目需要的 4,238 张图。

---

### 2. 15k train 和 500 held-out eval 是怎么切的

因为同一张胸片可能对应多个 QA，如果按行随机切分，就可能出现：

- 同一张图的 QA1 在 train。
- 同一张图的 QA2 在 eval。

这会造成视觉信息泄漏。模型虽然没见过 eval 的问题，但已经见过同一张图。

所以项目采用 **image-level split**：

- 固定抽取 15,000 条训练 QA。
- 固定抽取 500 条 held-out eval QA。
- 同一 image 的所有 QA 只能进入同一个集合。
- Train/Eval image overlap = 0。
- 图片校验：`available_rate = 1.0`，`missing_images = 0`。

在面试中可以这样讲：

> “我没有直接 row-level random split，因为 Medical-CXR-VQA 一张图对应多个问题。为了防止同一图像跨训练和评测泄漏，我做了 image-level split，并且固定 seed，后续所有模型都在同一批 500 条 held-out eval 上比较。”

注意：当前是 image-level split，不是 patient-level split。更严格的下一步是 patient-level split，防止同一患者不同检查跨 train/eval。

---

### 3. 500 held-out eval 在项目里到底充当什么数据

这个问题要讲清楚，避免把 validation 和 test 混在一起。

项目里有两类“eval”：

| 名称 | 来源 | 用途 | 是否参与训练 |
|---|---|---|---|
| smoke 训练里的 eval loss | `cxr_vqa_smoke` 内部按 `val_size: 0.05` 切出 | 检查训练流程、数据格式、loss 是否正常 | 不参与梯度更新，但来自 smoke 小训练集内部 |
| 固定 500 held-out eval | image-level split 单独留出 | 所有模型统一生成、算指标、做 badcase | 不参与训练 |

所以，**100 条 smoke 训练后出现 eval loss，不是用了 500 held-out eval**。

它来自配置：

```yaml
# configs/llamafactory_qwen25vl_3b_lora_sft_smoke.yaml
val_size: 0.05
per_device_eval_batch_size: 1
eval_strategy: steps
eval_steps: 50
```

这只是训练过程中的小验证集，用来确认 smoke run 能正常保存 adapter、loss 不爆炸、图像能加载。

固定 500 held-out eval 则通过脚本单独跑：

```bash
python scripts/baseline_qwen25vl_vqa_eval.py ...
python scripts/evaluate_vqa_outputs.py ...
```

严格说，因为我们多轮实验都看了这 500 条结果并据此调整数据，它在项目中更像 **held-out dev/eval set**（预留测试集），不是最终 blind test（盲测试集，在训练阶段看不到它的结果，不会根据它的结果去调整模型）。面试中可以说：

> “这 500 条是固定 held-out eval，用于项目内公平比较和 badcase 驱动迭代。”

---

### 4. 每轮 SFT 数据到底有什么区别

不要只说 Base、15k、Targeted Replay 这类英文名。更好的说法是“这一轮训练数据怎么构造，想解决什么问题”。

| PPT 推荐名称 | 内部名称 | 初始化 | 本轮训练数据 | 目的 |
|---|---|---|---|---|
| 原始基座模型 | Base | Qwen2.5-VL-3B-Instruct | 无 | 看通用 VLM 原始能力 |
| 通用胸片 VQA 微调 | 15k SFT | Base | 固定 15,000 条通用 VQA，覆盖六类题型 | 学医学胸片问答格式和短标签答案 |
| 弱项专项强化 | Targeted 5k | 15k adapter | 5,000 条弱项样本，无普通回放 | 强化 location、level、type，并压低阴性题误报 |
| 弱项强化 + 通用样本回放 | Targeted Replay 6k | 15k adapter | 3,800 条弱项 + 2,200 条普通回放 | 减轻只训困难样本造成的遗忘和过度保守 |
| 阳性召回再平衡 | Presence-Balanced 6k | Replay 6k adapter | presence 正负样本 + abnormality + view + 普通回放 | 提高阳性召回，观察 FP/FN 权衡 |

#### 15k SFT：通用胸片 VQA 微调

数据来自固定 15k train，覆盖六类题型：

- `presence`：是否存在某异常，答案多为 yes/no。
- `abnormality`：图像里有哪些异常，多标签短答案。
- `level`：严重程度，如 small、moderate。
- `location`：位置，如 right area、bilateral area。
- `view`：拍摄体位，如 PA/AP。
- `type`：异常属性或类型。

目标不是专门解决某个弱项，而是先让 Qwen2.5-VL 从通用回答风格适配到胸片 VQA 的短标签空间。

#### Targeted 5k：弱项专项强化

构造脚本：`scripts/build_targeted_sft_subset.py`

默认配额：

| 桶 | 数量 | 采样逻辑 |
|---|---:|---|
| location | 1,500 | 从 15k train 中 `question_type == location` 随机抽 |
| level | 1,250 | 从 15k train 中 `question_type == level` 随机抽 |
| type | 1,000 | 从 15k train 中 `question_type == type` 随机抽 |
| abnormality | 750 | 从 15k train 中 `question_type == abnormality` 随机抽 |
| presence_negative | 500 | 从 `question_type == presence` 且 `answer == no` 中随机抽 |

这个版本没有通用样本回放，所以它是一个“偏科训练集”。结果表明它确实降低了 yes/no false positive，但也让 false negative 增多，location/level/type 还回退，说明模型变得过度保守。

#### Targeted Replay 6k：弱项强化 + 通用样本回放

构造脚本：`scripts/build_targeted_replay_sft_subset.py`

默认配额：

| 桶 | 数量 | 说明 |
|---|---:|---|
| location | 1,200 | 弱项定位样本 |
| level | 900 | 严重程度样本 |
| type | 900 | 异常类型样本 |
| abnormality | 500 | 异常多标签样本 |
| presence_negative | 300 | 阴性存在性样本 |
| general_replay | 2,200 | 从 15k train 中排除前面已选样本后随机抽取 |

这里的 2,200 条 **不是严格按原始六类比例分层采样**，而是从原 15k 中排除已选弱项样本后的剩余池随机抽取。它近似起到“复习原任务分布”的作用，但不能严谨地说完全保持原分布。

面试中建议这样说：

> “我把它叫通用回放，是因为它来自原 15k 训练池中未被专项桶选中的剩余样本，用随机采样保留一部分原任务分布。它不是严格分层保持原分布，这是后续可改进点。”

#### Presence-Balanced 6k：阳性召回再平衡

构造脚本：`scripts/build_presence_balanced_replay_sft_subset.py`

默认配额：

| 桶 | 数量 | 说明 |
|---|---:|---|
| target_positive_presence | 1,800 | 气胸、胸腔积液、水肿、肺炎、骨折等重点 finding 的阳性 presence |
| other_positive_presence | 600 | 其他阳性 presence |
| negative_presence | 1,200 | 阴性 presence |
| abnormality_yes | 500 | 答案为 yes 的 abnormality |
| abnormality_no | 500 | 答案为 no 的 abnormality |
| view_replay | 300 | 保留 view 能力 |
| general_replay | 1,100 | 从未选中样本池随机抽 |

这里出现了 oversampling：重点阳性 presence 源数据约 1,105 条，被采样到 1,800 条，因此有重复样本。它的作用是提高 positive recall，但副作用是 false positive 回升。

---

## 二、方法

### 1. 为什么先做 SFT，不直接做 RL/DPO

这个项目的目标是可复现的医学 VLM 后训练闭环。

先做 LoRA SFT 的理由：

- Medical-CXR-VQA 有明确监督答案，适合 SFT。
- 单卡 RTX 4090 48GB 上 LoRA 成本可控，迭代快。
- 医学场景风险高，先建立稳定 supervised baseline，再谈 preference/DPO 更稳妥。
- LLaMA-Factory 已支持 Qwen2.5-VL 多模态 LoRA 训练，工程上不需要从零造轮子。

---

### 2. Base 输出长句是否和提问方式有关

有关。

通用 instruct 模型会受 prompt 影响。如果 prompt 明确要求“只回答 yes/no 或短标签”，Base 的长句问题可能会缓解。

但本项目固定 prompt 的原因是：

- 所有模型使用同一套输入格式，保证比较公平。
- 先观察原始 Qwen2.5-VL 在胸片 VQA 数据集上的自然行为。
- SFT 的目标之一就是让模型稳定适配医学 VQA 的短答案标签空间。

所以，不能把 15k SFT 的提升全部解释为“视觉能力增强”。更准确的解释是：

> “15k SFT 同时完成了领域概念适配、输出格式适配和部分视觉问答能力提升。为了避免高估视觉能力，后续又加入了分题型、组件级、报告证据支持率等评估。”

Baseline 的原始回答可以看服务器文件：

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_base_eval_500_outputs.jsonl
```

每行是一个样本，包含 `question`、`answer`、`prediction`、`path` 等字段。

---

### 3. 定向增强有没有把 15k adapter 融合进基座模型

没有做 merge-and-unload 这种物理融合。

项目里的继续训练方式是：

```yaml
model_name_or_path: /root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct
adapter_name_or_path: /root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_15k
```

也就是：

1. 加载原始 Qwen2.5-VL-3B-Instruct。
2. 加载上一轮 LoRA adapter。
3. 在这个 adapter 初始化的基础上继续训练。
4. 输出新的 adapter 目录。

所以，Targeted 5k 和 Targeted Replay 6k 的起点不是纯 Base，而是 15k adapter。Presence-Balanced 6k 的起点则是 Replay 6k adapter。

对应配置：

```text
configs/llamafactory_qwen25vl_3b_lora_sft_targeted_5k.yaml
configs/llamafactory_qwen25vl_3b_lora_sft_targeted_replay_6k.yaml
configs/llamafactory_qwen25vl_3b_lora_sft_presence_balanced_replay_6k.yaml
```

面试中可以这样说：

> “我没有把 adapter merge 到 base 权重里，而是通过 LLaMA-Factory 的 `adapter_name_or_path` 从上一轮 LoRA adapter 继续训练。这样每轮 adapter 都可单独保存、回滚和比较。”

---

### 4. 一步步发现什么问题，又怎么优化

| 阶段 | 观察到的问题 | 动作 | 结果 |
|---|---|---|---|
| Base | 输出不稳定，常生成长句；overall relaxed 只有 32.4% | 做 15k 通用 SFT | relaxed 提升到 59.8%，yes/no 提升到 83.33% |
| 15k SFT | location、type 仍弱；yes/no 有 20 个 FP | 做 Targeted 5k，增加弱项和阴性 presence | FP 20→13，但 FN 18→25，location 还下降 |
| Targeted 5k | 偏科训练导致过度保守和遗忘 | 加 2,200 条 general replay，LR 降到 1e-5 | relaxed 到 60.4%，FP 保持低 14，location 到 29.85% |
| Replay 6k | FP 低，但 FN 较高，Sensitivity 只有 80.00% | 做 Presence-Balanced，增加阳性 presence | Sensitivity 到 84.55%，FN 到 17，但 FP 回升到 21 |

最终项目主模型建议选择 **弱项强化 + 通用样本回放（Targeted Replay 6k）**，因为它更符合“医疗 AI 标注质控”场景：更少误报，便于批量坏例筛查。

Presence-Balanced 6k 不是失败，而是一个召回型消融：它说明通过阳性样本再平衡可以提高 recall，但会牺牲 specificity。

---

### 5. Recall 是什么指标

Recall 在二分类里也叫 **Sensitivity / 阳性召回率**：

```text
Recall = TP / (TP + FN)
```

含义是：所有真实阳性样本中，模型成功识别出来的比例。

在本项目里：

- 对 yes/no presence 题，recall/sensitivity 衡量模型漏不漏阳性病灶。
- False Negative 越多，recall 越低。
- Presence-Balanced 6k 的目标就是提高 recall，减少漏报。

与它相对的是 Specificity：

```text
Specificity = TN / (TN + FP)
```

含义是：所有真实阴性样本中，模型正确判断为阴性的比例。

Replay 6k specificity 高，说明误报少；Presence-Balanced recall 高，说明漏报少。二者是医疗模型选择中的典型 trade-off。

---

## 三、测试

### 1. 为什么是 exact、relaxed、yes/no、question_type 四类指标

这里容易误解。它们不是四种题型，而是四个评估视角。

Medical-CXR-VQA 原本有六类问题：presence、abnormality、level、location、view、type。

项目指标分成：

| 指标视角 | 作用 | 是否覆盖六类题型 |
|---|---|---|
| Exact Match | 预测和标准答案完全一致 | 覆盖全部样本 |
| Relaxed Accuracy | 允许轻量归一化和包含关系 | 覆盖全部样本 |
| Yes/No Accuracy | 只评估答案是 yes/no 的样本 | 主要覆盖 presence，也可能覆盖其他 yes/no 题 |
| Question-Type Grouped | 按六类题型分别统计 exact/relaxed/yes-no | 就是原始六类问题的分组评估 |

也就是说：

> 三个 overall 指标看总体表现，question_type grouped 再看六类问题各自表现。

之前截图里只展示了前三个 overall 指标和四个题型，是为了 PPT 简洁；但面试准备和附录应该放完整表。

---

### 2. 指标怎么计算

评估脚本：

```text
scripts/evaluate_vqa_outputs.py
```

核心逻辑：

#### Exact Match

先做小写、去掉结尾标点、空白归一化，然后完全相等才算对。

```text
normalize(prediction) == normalize(answer)
```

#### Relaxed Accuracy（允许答案详略不同，也就是允许预测值和真实值的包含关系）

在 Exact Match 基础上，允许包含关系：

```text
pred == ref
or ref in pred
or pred in ref
```

例如：

- 标准答案：`right area`，预测：`right area.`，去掉结尾标点符号后就完全相等了，属于Exact Match。
- ![image-20260617182924582](C:\Users\Lenovo\AppData\Roaming\Typora\typora-user-images\image-20260617182924582.png)

它适合短标签 VQA，但也有风险：如果模型输出长句且包含正确标签，可能被算对。所以后续补充了 response style 和 report-grounded evaluation。

#### Yes/No Accuracy

只看标准答案首 token 能归一为 yes/no 的样本：

```text
answer_yn = yes/no
prediction_yn = yes/no
answer_yn == prediction_yn
```

![image-20260617183649456](C:\Users\Lenovo\AppData\Roaming\Typora\typora-user-images\image-20260617183649456.png)

#### Question-Type Grouped

按 `question_type` 分组，对每一组重复计算 exact、relaxed、yes/no。

---

### 3. 固定 500 held-out eval 的完整指标表

#### Overall 指标

| 指标 | 原始基座 | 通用 15k 微调 | 弱项专项 5k | 弱项 + 通用回放 6k | 阳性召回再平衡 6k |
|---|---:|---:|---:|---:|---:|
| Exact Match | 28.0% | 56.4% | 55.6% | **57.6%** | **57.6%** |
| Relaxed Accuracy | 32.4% | 59.8% | 59.0% | 60.4% | **61.2%** |
| Yes/No Accuracy | 58.33% | 83.33% | 83.33% | **84.21%** | 83.33% |

#### 六类问题的 Relaxed Accuracy

| 题型 | 原始基座 | 通用 15k 微调 | 弱项专项 5k | 弱项 + 通用回放 6k | 阳性召回再平衡 6k |
|---|---:|---:|---:|---:|---:|
| view | 33.87% | 100.00% | 100.00% | 100.00% | 100.00% |
| presence | 69.78% | 83.45% | 84.89% | **86.33%** | 83.45% |
| location | 10.45% | 26.87% | 23.88% | **29.85%** | **29.85%** |
| level | 1.39% | **45.83%** | 43.06% | 43.06% | **45.83%** |
| abnormality | 29.75% | 52.07% | 51.24% | 51.24% | **56.20%** |
| type | 0.00% | **17.95%** | 15.38% | **17.95%** | **17.95%** |

#### Presence / Yes-No 风险指标

| 指标 | 通用 15k 微调 | 弱项 + 通用回放 6k | 阳性召回再平衡 6k |
|---|---:|---:|---:|
| TP | 92 | 88 | **93** |
| TN | 98 | **104** | 97 |
| FP | 20 | **14** | 21 |
| FN | 18 | 22 | **17** |
| Sensitivity / Recall | 83.64% | 80.00% | **84.55%** |
| Specificity | 83.05% | **88.14%** | 82.20% |

#### 报告证据支持率，Targeted Replay 6k

| 维度 | 标准答案支持率 | 模型答案支持率 | 差距 |
|---|---:|---:|---:|
| Overall | 64.90% | 38.63% | 26.27pp |
| Abnormality | 59.70% | 32.84% | 26.86pp |
| Level | 75.44% | 46.15% | 29.29pp |
| Location | 63.33% | 27.59% | 35.74pp |
| Presence | 57.35% | 49.26% | 8.09pp |
| Type | 87.18% | 15.38% | 71.80pp |

这个表说明：普通 VQA 指标提高了，但 location、type、level 的医学证据缺口仍大，所以不能把模型包装成临床诊断系统。

---

### 4. 每次评估的正确/错误结果在哪里

服务器上主要看这些 JSONL 输出。它们是一行一个样本，包含问题、标准答案、模型预测、图片路径等字段。正确和错误可以通过 `answer` / `prediction` 对比，或用 badcase 脚本筛。

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_base_eval_500_outputs.jsonl
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_15k_eval_500_outputs.jsonl
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_targeted_5k_eval_500_outputs.jsonl
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_outputs.jsonl
```

对应指标文件：

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_base_eval_500_metrics.json
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_15k_eval_500_metrics.json
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_targeted_5k_eval_500_metrics.json
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_metrics.json
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/qwen25vl_3b_lora_presence_balanced_replay_6k_eval_500_metrics.json
```

生成过程报告：

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/*generate_report.json
```

badcase 和对比分析：

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/vqa_badcase_analysis.json
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/vqa_badcase_analysis.md
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/targeted_replay_6k_vs_15k_badcase_analysis.md
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/reports/badcase_gallery_base_vs_replay6k.md
```

训练日志和 adapter：

```text
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_smoke/
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_15k/
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_targeted_5k/
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_targeted_replay_6k/
/root/yijia-tmp/medical-vlm-cxr-vqa-post-training/experiments/qwen25vl_3b_lora_sft_presence_balanced_replay_6k/
```

常用查看命令：

```bash
head -n 3 reports/qwen25vl_3b_base_eval_500_outputs.jsonl
head -n 3 reports/qwen25vl_3b_lora_targeted_replay_6k_eval_500_outputs.jsonl
grep -n '"prediction"' reports/qwen25vl_3b_base_eval_500_outputs.jsonl | head
```

---

### 5. PPT 展示时建议怎么放测试结果

建议不要只放三个 overall 指标，也不要只放四个题型。可以用一张主表 + 两张附表。

主表放：

- Exact Match
- Relaxed Accuracy
- Yes/No Accuracy
- Presence relaxed
- Location relaxed
- Abnormality relaxed
- FP
- FN
- Sensitivity / Recall
- Specificity

如果空间有限，`view` 可以放附录，因为它很快达到 100%；`type` 也建议放附录或单独讲“仍未解决”，避免主表过宽。

推荐主表：

| 指标 | 通用 15k 微调 | 弱项 + 通用回放 6k | 阳性召回再平衡 6k |
|---|---:|---:|---:|
| Relaxed Accuracy | 59.8% | 60.4% | **61.2%** |
| Yes/No Accuracy | 83.33% | **84.21%** | 83.33% |
| Presence relaxed | 83.45% | **86.33%** | 83.45% |
| Location relaxed | 26.87% | **29.85%** | **29.85%** |
| Abnormality relaxed | 52.07% | 51.24% | **56.20%** |
| False Positive | 20 | **14** | 21 |
| False Negative | 18 | 22 | **17** |
| Sensitivity / Recall | 83.64% | 80.00% | **84.55%** |
| Specificity | 83.05% | **88.14%** | 82.20% |

讲解重点：

- 如果目标是标注质控和减少无中生有，选择 Replay 6k，因为 FP 最低、specificity 最高。
- 如果目标是筛查型召回，Presence-Balanced 更合适，因为 FN 最低、recall 最高。
- 这个项目的价值不是“某一个模型绝对最好”，而是能根据用户场景解释模型选择。

---

### 6. 科学依据与局限

这些指标的依据来自 VQA 与医学模型评估的常见需求：

- Exact Match：短答案任务的基础指标。
- Relaxed Accuracy：缓解短语包含导致的机械扣分。
- Yes/No Accuracy：医学 presence 问题非常关键，必须单独看。
- Question-Type Grouped：防止 overall accuracy 掩盖 location/type/level 等弱项。
- Sensitivity / Specificity：医学二分类风险分析常用，分别对应漏报和误报。
- Report Support Rate：用放射报告做证据约束，分析潜在幻觉和无证据预测。

但要主动承认局限：

- 500 条 eval 适合项目迭代，不足以支撑强统计结论。
- 多轮实验看过这 500 条，因此它不是最终 blind test。
- Relaxed Accuracy 可能高估长句答案，需要配合 response style 和报告证据评估。
- 报告证据支持率不是临床真值，只能叫 evidence support / 证据支持。
- Location 绝对值仍低，不能包装成可靠临床定位能力。

