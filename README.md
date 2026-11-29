# 衣境 · 对话数字衣橱

本地运行的三维人物试衣工作台：人物照片 → Qwen 工具调度 → LHM++ 原始版本 V0 → 二维试衣 → 人工确认 → LHM++ 新版本 V1 → 动作视频。二维试衣可选 FASHN VTON 1.5 或本机调参版 CatV2TON。

## 功能

- 1–4 张同人照片联合重建，三维高斯自由视角预览。
- 两套二维试衣模型可选：FASHN VTON 1.5（上装 / 下装 / 连衣裙）与 CatV2TON（上装 / 下装 / 连体 / 内搭 / 外套五类掩码），服装类别随所选模型切换。
- 候选图支持悬停放大镜与全屏查看，再决定保存新版本或重新试衣。
- V0/V1 版本保留、撤销；对比时左右两侧版本可自由选择；预设舞蹈、太极、跳跃及 MP4 下载。
- 本机 Qwen3.5-4B 量化模型负责文字理解与受限工具调度。
- 简约三栏工作台、拖拽上传、聊天和移动端布局。

## 目录

- `demo/avatar.html`、`avatar.css`、`avatar.js`：主界面。
- `demo/avatar_backend.py`、`serve_studio.py`：工作流与任务服务。
- `demo/run_fashn.py`、`run_catvton.py`：两套二维试衣执行器，均在 WSL 内运行。
- `demo/run_lhm_verify.py`、`lhm_animation.py`：三维重建与动作。
- `demo/serve_qwen.py`：本机 CPU 对话服务。
- `demo/download_avatar_models.py`、`download_catvton_models.py`：分别下载三维链路与 CatV2TON 所需权重。
- `demo/env_config.py`：读取本机路径配置；`local_env.json`、`local_env.cmd` 为各机器私有文件，不进 Git。
- `vendor/LHM-plusplus-main`：当前使用的上游源码快照（不含权重与人体资产）。
- `vendor/CatV2TON-modules`：CatV2TON 调参版模块文件快照（不含 vendored 依赖与权重）。
- `docs/SETUP.md`：组员部署步骤及现有机器路径约定。
- `docs/CATV2TON_CHANGES.md`：CatV2TON 调参版本相对官方的改动记录。

## 本机环境配置

解释器、权重目录、HF 缓存和 WSL 发行版名统一放在 `demo/local_env.json`，该文件与 `demo/local_env.cmd` 已加入 `.gitignore`，不随仓库分发。

| 键 | 含义 |
|---|---|
| `wsl_distro` | WSL 发行版名称 |
| `python.lhm` / `python.fashn` / `python.catvton` | 三个 WSL 解释器路径 |
| `weights.windows` / `weights.wsl` | 模型权重目录的 Windows 与 WSL 视图 |
| `catvton_home.windows` / `catvton_home.wsl` | CatV2TON 副本路径 |
| `hf_cache.windows` / `hf_cache.wsl` | HuggingFace 缓存目录 |
| `hf_home.windows` / `hf_home.wsl` | FASHN 下载缓存目录 |
| `hf_endpoint` | HuggingFace 镜像地址 |

缺少该文件时 `env_config.py` 回落到默认值，服务仍能启动，但需要自行核对路径是否正确。

## 快速使用

已配置环境的开发机：双击 `demo/start_avatar_demo.cmd`（会先加载 `local_env.cmd` 中的 `AVATAR_PYTHON`），打开 http://127.0.0.1:8770/avatar.html 。

**新电脑不能只克隆后双击运行。** 需要安装 Python、WSL、CUDA 扩展并单独下载模型，再按上文创建 `local_env.json` 与 `local_env.cmd`，具体见 [部署说明](docs/SETUP.md) 与 [详细工作流](demo/README_AVATAR_WORKFLOW.md)。

已在 RTX 4060 Laptop 8GB 上验证：LHM++ 单图重建 316 秒（160000 高斯），FASHN 二维试衣 60.9 秒 / 峰值 3.64 GiB，CatV2TON 二维试衣 126 秒 / 峰值 4.90 GiB，动作视频 72 帧 15fps。Qwen 使用 CPU，FASHN、CatV2TON 与 LHM++ 串行使用 GPU。

## 仓库范围

本仓库保存项目源码、网页依赖、开发说明与下载脚本。模型权重、虚拟环境、人体先验、上传照片、对话记录、历史生成结果、课程论文和汇报文件不进 Git；本地原文件保留。权重由 `demo/download_avatar_models.py`（FASHN、DWPose、Qwen）与 `demo/download_catvton_models.py`（CatV2TON）拉取，不随仓库分发。CatV2TON 为仓库外的独立副本，其调参改动记录在 `docs/CATV2TON_CHANGES.md`，源码本身不并入本仓库。

质量检查目前为人工确认，尚未接入自动视觉质检。两套试衣模型结果不同：FASHN 较快、显存占用低；CatV2TON 使用 512-64K 权重与本机调参（关闭 VAE tiling、掩码池化核 9），衣物边缘更锐但推理更慢。衣物背面、身份和服装细节可能失真，V1 是重新重建而非仅替换 V0 材质。动作以视频呈现，网页中的自由旋转预览为静态人物。

## 第三方许可

第三方源码与渲染库保留各自 LICENSE。LHM++ 的权重、SMPL-X/FLAME 等人体资产另有授权要求，不随源码仓库重新分发。CatV2TON 源码为 CC BY-NC-SA 4.0，其权重与 DensePose/SCHP 资产同样有独立授权。详见 [第三方来源](docs/THIRD_PARTY.md)。项目自有代码暂未授予对外开源许可证，供团队内部协作。
