# File Map

## 根目录

- `AGENTS.md`：项目协作规则、路径规范、训练和评估原则。
- `README.md`：GitHub 半公开项目门面，包含项目简介、核心结果、结构和合规边界。
- `demo/index.html`：静态脱敏演示页，展示模型对比、数据迭代、FP/FN trade-off 和合成示例。
- `docs/project_plan.md`：项目动机、主线、阶段计划和简历叙事。
- `docs/project_summary_beginner_v1.md`：入门者友好项目总结，解释术语、流程、原因、过程和结果。
- `docs/resume_star_packaging.md`：基于用户案例的 STAR 法则简历 bullet 和面试讲法。
- `docs/interview_ppt_deep_dive.md`：大厂大模型算法面试 PPT 主线、逐页要点、追问方向和附录素材。
- `docs/public_release_plan.md`：半公开发布边界，说明哪些内容可公开、哪些内容必须私有。
- `docs/github_publish_steps.md`：GitHub 私有/公开仓库发布步骤和 Pages demo 开启方式。
- `docs/data_strategy.md`：Medical-CXR-VQA 数据策略、划分、审计和扩展数据。
- `docs/autodl_qwen25vl_runbook.md`：AutoDL 环境、LLaMA-Factory、模型缓存、smoke test runbook。
- `docs/yijiayun_qwen25vl_runbook.md`：易嘉云 RTX 4090 48GB 环境、路径、LLaMA-Factory 安装、Day 2 执行顺序。
- `docs/auxiliary_grounding_runbook.md`：MIMIC-CXR reports 与 Chest ImaGenome 辅助证据接入、对齐和回传步骤。

## context

- `docs/context/current_state.md`：当前项目状态和下一步。
- `docs/context/file_map.md`：文件职责地图。

## scripts

- `scripts/check_env.py`：检查 Python、CUDA、PyTorch 和关键包，输出 `reports/env_check.json`。
- `scripts/export_medical_cxr_vqa_metadata.py`：从 HF dataset 或本地数据文件导出 Medical-CXR-VQA 元数据 JSONL。
- `scripts/audit_medical_cxr_vqa.py`：审计 HF dataset 或本地 json/jsonl/parquet/csv 数据，输出 `reports/medical_cxr_vqa_audit.json`。
- `scripts/prepare_cxr_vqa_splits.py`：从审计后数据中生成 15k train 和 500 eval，支持 image-level split。
- `scripts/make_required_image_manifest.py`：从 train/eval split 生成所需 MIMIC-CXR-JPG 图片清单和缺失图片报告。
- `scripts/summarize_required_image_paths.py`：汇总所需图片路径属于哪些 p-folder、subject 和 study，辅助选择性下载。
- `scripts/copy_required_images.py`：从已有 MIMIC-CXR-JPG 大目录中复制 required image 清单对应图片到项目图像根目录。
- `scripts/convert_to_llamafactory_qwen2vl.py`：转换为 LLaMA-Factory Qwen2.5-VL 多模态 SFT 格式。
- `scripts/validate_llamafactory_vl_data.py`：验证 LLaMA-Factory 多模态 SFT JSON 的字段、`<image>` 标签和图片可用性。
- `scripts/baseline_qwen25vl_vqa_eval.py`：对 held-out CXR VQA 样本运行 Qwen2.5-VL baseline 生成。
- `scripts/evaluate_vqa_outputs.py`：评测 VQA 输出，包含 exact match、relaxed accuracy、yes/no accuracy、question_type 分组和幻觉 flag 占位。
- `scripts/compare_eval_metrics.py`：对比 base 与 SFT 指标报告，输出 overall 和 question_type 分组 delta。
- `scripts/analyze_vqa_badcases.py`：对比 base/SFT 输出，生成 badcase 分桶、轻量幻觉 flags 和 Markdown 分析报告。
- `scripts/build_targeted_sft_subset.py`：构建面向 location/type/level 和 negative presence 的 targeted 5k SFT 子集。
- `scripts/build_targeted_replay_sft_subset.py`：构建带 general replay 的 targeted 6k SFT 子集，降低继续训练遗忘风险。
- `scripts/build_presence_balanced_replay_sft_subset.py`：构建 presence 正负更均衡的 replay 6k 消融数据。
- `scripts/medical_normalized_metrics.py`：带医学同义词、severity、location 和 multi-label 的归一化指标。
- `scripts/presence_confusion_matrix.py`：yes/no presence 混淆矩阵、false positive / false negative 分析。
- `scripts/location_laterality_region_metrics.py`：location 题的 side / region / anatomy 组件级评估。
- `scripts/abnormality_multilabel_metrics.py`：abnormality/type 的多标签 precision、recall、F1 和错误标签分析。
- `scripts/response_style_analysis.py`：分析 base / SFT 输出长度、是否短标签化、是否 verbose。
- `scripts/build_badcase_gallery.py`：构建面向面试复盘的 badcase gallery。
- `scripts/inspect_auxiliary_archives.py`：不解压检查 MIMIC-CXR reports / Chest ImaGenome zip 文件结构。
- `scripts/build_mimic_report_index.py`：从 `mimic-cxr-reports.zip` 构建 `study_id` 级报告文本索引。
- `scripts/align_reports_to_cxr_vqa.py`：把 VQA 输出按 `study_id` 对齐报告，并统计 answer / prediction 的文本支持。
- `scripts/profile_chest_imagenome_zip.py`：初探 Chest ImaGenome zip 的结构化文件、字段和与 eval `dicom_id` 的关联。
- `scripts/report_grounded_vqa_analysis.py`：升级版报告证据评估，支持 presence 否定识别、location 组件级支持和 level severity 支持。
- `scripts/chest_imagenome_view_eval.py`：用 Chest ImaGenome `ViewPosition` 元数据对 `view` 题做结构化校验。
- `scripts/bootstrap_yijiayun_env.sh`：易嘉云环境 bootstrap 和项目环境检查脚本。
- `scripts/smoke_qwen25vl_generate.py`：Qwen2.5-VL-3B 最小加载和生成 smoke 脚本。
- `scripts/download_qwen25vl_model.py`：Qwen2.5-VL-3B Hugging Face snapshot 多线程下载、重试和本地校验脚本。
- `scripts/download_qwen25vl_model_tmux.sh`：在 tmux 中启动模型下载的包装脚本。

## configs

- `configs/llamafactory_qwen25vl_3b_lora_sft_smoke.yaml`：Qwen2.5-VL-3B LoRA SFT smoke 配置占位。
- `configs/llamafactory_qwen25vl_3b_lora_sft_15k.yaml`：Qwen2.5-VL-3B LoRA SFT 15k full 配置占位。
- `configs/llamafactory_qwen25vl_3b_lora_sft_targeted_5k.yaml`：从 15k adapter 继续训练的 targeted 5k LoRA SFT 配置。
- `configs/llamafactory_qwen25vl_3b_lora_sft_targeted_replay_6k.yaml`：从 15k adapter 继续训练的 targeted replay 6k LoRA SFT 配置。
- `configs/llamafactory_qwen25vl_3b_lora_sft_presence_balanced_replay_6k.yaml`：presence-balanced replay 6k 消融配置。

## data

- `data_raw/`：本地原始数据占位，不提交大文件。
- `data_processed/`：审计、split、LLaMA-Factory 转换后的本地中间数据占位。

## outputs

- `reports/`：环境检查、数据审计、评测、badcase 报告。
- `experiments/`：实验记录、训练日志引用、模型输出样本和复盘材料。
- `private_artifacts/`：从服务器回传压缩包解出的私有结果，仅供本地生成公开材料，已被 `.gitignore` 排除。
