# Current State

更新时间：2026-06-18

## 当前阶段

项目已经完成从 Day 1 初始化到第一轮完整闭环：

1. Medical-CXR-VQA 数据审计。
2. 15k train / 500 held-out eval image-level split。
3. 必需 MIMIC-CXR-JPG 图像子集抽取和上传校验。
4. Qwen2.5-VL-3B-Instruct baseline 500 eval。
5. Qwen2.5-VL-3B LoRA SFT smoke。
6. 15k LoRA SFT full。
7. 15k adapter 500 held-out eval。
8. badcase / 幻觉分析。
9. targeted 5k 定向增强消融。
10. targeted replay 6k 定向增强。
11. presence-balanced replay 6k 消融。
12. report / Chest ImaGenome auxiliary grounding 准备。

当前最推荐的项目结论是：`targeted replay 6k` 可以作为产品导向最终模型，`15k full` 保留为强基线与稳定对照，`presence-balanced replay 6k` 作为召回导向消融。

## 关键路径

- Windows 本地项目：`C:\Users\Lenovo\Desktop\medical-vlm-cxr-vqa-post-training`
- 易嘉云项目：`/root/yijia-tmp/medical-vlm-cxr-vqa-post-training`
- 易嘉云 LLaMA-Factory：`/root/yijia-tmp/LLaMA-Factory`
- Qwen2.5-VL-3B 模型：`/root/yijia-tmp/models/Qwen2.5-VL-3B-Instruct`
- 图像根目录：`/root/yijia-tmp/datasets/MIMIC-CXR-JPG`

## 数据状态

- Medical-CXR-VQA 元数据：78,124 条 QA。
- 固定训练集：15,000 条。
- 固定 held-out eval：500 条。
- 划分方式：image-level split。
- train/eval image overlap：0。
- 必需唯一图像：4,238 张。
- 上传后图像校验：`available_rate = 1.0`，`missing_images = 0`。

## 已完成评测

| 模型 | Exact | Relaxed | Yes/No |
|---|---:|---:|---:|
| Base Qwen2.5-VL-3B | 0.280 | 0.324 | 0.5833 |
| LoRA SFT 15k | 0.564 | 0.598 | 0.8333 |
| Targeted 5k continued | 0.556 | 0.590 | 0.8333 |
| Targeted replay 6k | 0.576 | 0.604 | 0.8421 |
| Presence-balanced replay 6k | 0.576 | 0.612 | 0.8333 |

## 当前验收判断

`targeted replay 6k` 达到当前阶段验收标准：

- 500 条 held-out eval 全部生成成功。
- 整体 exact / relaxed / yes-no 均优于 15k full。
- `location` 从 15k 的 0.2687 提升到 0.2985。
- `presence` 从 15k 的 0.8345 提升到 0.8633。
- false positive yes/no 从 15k 的 20 下降到 14。
- 相比 targeted 5k，replay 设计明显缓解了过度保守问题。

保留风险：

- `level` 从 0.4583 下降到 0.4306。
- `abnormality` 从 0.5207 下降到 0.5124。
- false negative yes/no 从 18 增加到 22。

因此最终表述应是：replay 6k 是更符合“降低误报、改善定位、服务辅助阅片”的产品导向模型；15k full 是更均衡的强基线。

`presence-balanced replay 6k` 的定位：

- relaxed accuracy 最高，`abnormality` 从 15k 的 0.5207 提升到 0.5620。
- positive recall 更高，但 false positive 从 replay6k 的 14 回升到 21。
- 更适合作为“召回/异常发现增强”的消融，不建议替代 `targeted replay 6k` 做幻觉控制主模型。

## 下一步

当前已完成 report / Chest ImaGenome auxiliary grounding 阶段，并进入项目总结、简历包装和 GitHub 半公开发布阶段。

已固化的最终补充结论：

- MIMIC-CXR 报告索引：227,835 条报告，500 held-out eval 报告覆盖率 1.0。
- Report-grounded v2.2：gold answer overall support 0.6490，model prediction support 0.3863。
- Chest ImaGenome view eval：metadata coverage 1.0，scored view rows 35，prediction matches metadata 1.0。
- 主模型仍选择 `targeted replay 6k`，presence-balanced 作为召回导向消融。

当前文档输出：

1. `docs/project_summary_beginner_v1.md`：入门者友好项目总结。
2. `docs/resume_star_packaging.md`：STAR 法则简历与面试包装。
3. `README.md`：GitHub 半公开项目门面。
4. `docs/public_release_plan.md`：公开/私有内容边界和合规检查清单。
5. `docs/github_publish_steps.md`：GitHub 私有仓库、公开仓库和 Pages demo 发布步骤。
6. `demo/index.html`：不含真实患者数据的静态演示 demo。

当前发布策略：

- 公开代码、配置、runbook、聚合指标和静态 demo。
- 不公开 MIMIC-CXR 图片、报告原文、Chest ImaGenome 原始文件、完整 train/eval JSONL、逐样本输出、report-grounded cases、adapter 权重。
- `reports_for_github_private.tar.gz` 已解压到本地 `private_artifacts/` 供整理使用，并已通过 `.gitignore` 排除。
