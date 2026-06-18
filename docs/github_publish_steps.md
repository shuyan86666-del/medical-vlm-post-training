# GitHub Publish Steps

本文档给出本项目的 GitHub 半公开发布步骤。默认建议采用“私有完整仓库 + 公开展示仓库”。

## 1. 本地发布前检查

在 Windows 项目根目录执行：

```powershell
cd C:\Users\Lenovo\Desktop\medical-vlm-cxr-vqa-post-training
git status --short --ignored
```

确认以下内容是 ignored：

```text
data_raw/
data_processed/
experiments/
private_artifacts/
reports_for_github_private.tar.gz
*.safetensors
*.bin
*.pt
*.pth
```

再做一次敏感字段搜索：

```powershell
rg -n "report_findings|report_impression|HF_TOKEN|api_key|Authorization" README.md docs demo configs reports scripts AGENTS.md .gitignore
```

允许出现：

- 脚本里的字段名；
- `docs/public_release_plan.md` 里的风险说明。

不允许出现：

- 真实放射报告正文；
- token、key、credential；
- 大段逐样本模型输出。

## 2. 私有完整仓库

适合保存完整工程过程、脚本、docs、聚合 reports。

```powershell
git add README.md AGENTS.md .gitignore configs docs demo scripts reports
git status --short
git commit -m "Prepare semi-public medical VLM project release"
git branch -M main
git remote add origin https://github.com/<your-name>/medical-vlm-cxr-vqa-post-training.git
git push -u origin main
```

如果 remote 已存在：

```powershell
git remote -v
git push -u origin main
```

建议先把 GitHub 仓库设为 **Private**，确认网页上没有误传数据后，再考虑公开展示版。

## 3. 公开展示仓库

推荐新建一个公开仓库，例如：

```text
medical-vlm-cxr-vqa-demo
```

从当前项目复制以下内容到公开仓库：

```text
README.md
AGENTS.md
.gitignore
configs/
docs/
demo/
scripts/
reports/*.md
reports/*summary*.md
reports/*metrics*.json
```

不要复制：

```text
private_artifacts/
data_raw/
data_processed/
experiments/
reports/*outputs*.jsonl
reports/*cases*.jsonl
reports/*badcase*.json
reports/*report_grounded*.json
reports/*alignment*.json
reports_for_github_private.tar.gz
```

## 4. GitHub Pages Demo

如果公开仓库包含 `demo/index.html`：

1. 打开 GitHub 仓库。
2. Settings -> Pages。
3. Build and deployment 选择 `Deploy from a branch`。
4. Branch 选择 `main`，Folder 选择 `/root`。
5. 保存后访问：

```text
https://<your-name>.github.io/<repo-name>/demo/
```

demo 是静态展示，不含真实图像、报告原文或在线推理。

## 5. 面试展示建议

面试时可以打开三个页面：

1. GitHub README：证明项目完整度。
2. `demo/index.html` 或 GitHub Pages：展示指标和产品 trade-off。
3. `docs/interview_ppt_deep_dive.md`：回答深挖问题。

如果面试官问为什么没有在线真实推理：

> “项目使用 MIMIC-CXR 相关数据，涉及受限医学影像和报告。公开 demo 只展示脱敏聚合结果；真实推理需要授权数据和私有环境运行。我更重视医学数据合规和可复现实验边界。”

