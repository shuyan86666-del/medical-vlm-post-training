# File Map

## 根目录

- `AGENTS.md`：项目协作规则、路径规范、训练和评估原则。
- `docs/project_plan.md`：项目动机、主线、阶段计划和简历叙事。
- `docs/data_strategy.md`：Medical-CXR-VQA 数据策略、划分、审计和扩展数据。
- `docs/autodl_qwen25vl_runbook.md`：AutoDL 环境、LLaMA-Factory、模型缓存、smoke test runbook。
- `docs/yijiayun_qwen25vl_runbook.md`：易嘉云 RTX 4090 48GB 环境、路径、LLaMA-Factory 安装、Day 2 执行顺序。

## context

- `docs/context/current_state.md`：当前项目状态和下一步。
- `docs/context/file_map.md`：文件职责地图。

## scripts

- `scripts/check_env.py`：检查 Python、CUDA、PyTorch 和关键包，输出 `reports/env_check.json`。
- `scripts/export_medical_cxr_vqa_metadata.py`：从 HF dataset 或本地数据文件导出 Medical-CXR-VQA 元数据 JSONL。
- `scripts/audit_medical_cxr_vqa.py`：审计 HF dataset 或本地 json/jsonl/parquet/csv 数据，输出 `reports/medical_cxr_vqa_audit.json`。
- `scripts/prepare_cxr_vqa_splits.py`：从审计后数据中生成 15k train 和 500 eval，支持 image-level split。
- `scripts/convert_to_llamafactory_qwen2vl.py`：转换为 LLaMA-Factory Qwen2.5-VL 多模态 SFT 格式。
- `scripts/evaluate_vqa_outputs.py`：评测 VQA 输出，包含 exact match、relaxed accuracy、yes/no accuracy、question_type 分组和幻觉 flag 占位。
- `scripts/bootstrap_yijiayun_env.sh`：易嘉云环境 bootstrap 和项目环境检查脚本。
- `scripts/smoke_qwen25vl_generate.py`：Qwen2.5-VL-3B 最小加载和生成 smoke 脚本。
- `scripts/download_qwen25vl_model.py`：Qwen2.5-VL-3B Hugging Face snapshot 多线程下载、重试和本地校验脚本。
- `scripts/download_qwen25vl_model_tmux.sh`：在 tmux 中启动模型下载的包装脚本。

## configs

- `configs/llamafactory_qwen25vl_3b_lora_sft_smoke.yaml`：Qwen2.5-VL-3B LoRA SFT smoke 配置占位。
- `configs/llamafactory_qwen25vl_3b_lora_sft_15k.yaml`：Qwen2.5-VL-3B LoRA SFT 15k full 配置占位。

## data

- `data_raw/`：本地原始数据占位，不提交大文件。
- `data_processed/`：审计、split、LLaMA-Factory 转换后的本地中间数据占位。

## outputs

- `reports/`：环境检查、数据审计、评测、badcase 报告。
- `experiments/`：实验记录、训练日志引用、模型输出样本和复盘材料。
