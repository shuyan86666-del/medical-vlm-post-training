# Current State

更新时间：2026-06-04

## 当前阶段

Day 2：易嘉云环境准备与数据审计前置。

项目已完成 Day 1 初始化。用户已创建易嘉云 RTX 4090 48GB GPU 主机，镜像选择建议为 `pytorch-2.6.0, cuda-12.6, python-3.12`。

易嘉云当前有 `/root/yijia-tmp` 和 `/root/yijia-pub` 两个数据盘。本项目统一使用 `/root/yijia-tmp`，因为它是快盘，实例关机数据不会丢失，适合放项目、模型、数据和实验输出；`/root/yijia-pub` 是公共慢盘，不用于本项目私有数据。

## 已完成

- 创建项目目录结构。
- 写入 `AGENTS.md`，固定项目使命、路径规则、环境策略、数据策略、训练顺序和评估原则。
- 写入项目计划、数据策略、AutoDL runbook。
- 写入 Day 1 脚本骨架。
- 写入 Qwen2.5-VL-3B LoRA SFT smoke / 15k 配置占位。
- 新增易嘉云 Qwen2.5-VL runbook。
- 新增易嘉云 bootstrap 检查脚本。

## 重要约束

- 不直接开始大训练。
- 先审计数据，再做 smoke，再 full run，再评测，再 badcase。
- Medical-CXR-VQA held-out eval 固定 500 条。
- 训练集不能泄漏到评测集。
- 优先 image-level split。
- 所有 JSON/JSONL 读写显式使用 `encoding="utf-8"` 或 `encoding="utf-8-sig"`。

## 已知待确认

- Medical-CXR-VQA 的真实字段名、图像字段名和本地图像组织方式。
- LLaMA-Factory 当前版本在易嘉云上的精确配置字段兼容性。
- LLaMA-Factory `data/dataset_info.json` 中本项目数据条目的最终名称。
- Qwen2.5-VL-3B-Instruct 在 48GB 4090 上的最优 `image_max_pixels`、batch size、LoRA target modules。

## Day 2 下一步

1. 在易嘉云运行 `scripts/bootstrap_yijiayun_env.sh` 或手动执行 runbook。
2. 下载或读取 Medical-CXR-VQA。
3. 跑数据审计。
4. 确认图像字段和图片路径。
5. 完成 LLaMA-Factory 多模态格式转换。
6. 准备 100 条 baseline eval smoke。
7. 确认 Qwen2.5-VL-3B 能加载和生成。
