# CatV2TON 调参版文件快照

本目录保存本机 CatV2TON 副本中被修改过的模块与新增文件，便于组员直接使用同一套生成参数。
CatV2TON 源码本身仍为仓库外独立副本，不整体并入本仓库。

- 上游：https://github.com/Zheng-Chong/CatV2TON
- 基线提交：`d8abdab`（2025-02-24）
- 改动说明：见 [`docs/CATV2TON_CHANGES.md`](../../docs/CATV2TON_CHANGES.md)

## 文件对应关系

| 本目录 | 覆盖到 CatV2TON 副本 |
|---|---|
| `modules/pipeline.py` | `<副本>/modules/pipeline.py` |
| `modules/cloth_masker.py` | `<副本>/modules/cloth_masker.py` |
| `modules/densepose.py` | `<副本>/modules/densepose.py` |
| `image_try_on_demo.py` | `<副本>/image_try_on_demo.py`（新增文件） |
| `upscale.py` | `<副本>/upscale.py`（新增文件） |
| `EXPERIMENTS.md` | `<副本>/EXPERIMENTS.md`（新增文件） |

覆盖前建议先备份原文件，或确认副本 `git status` 里这几个文件的状态。

```bash
cp -r vendor/CatV2TON-modules/modules/* <副本>/modules/
cp vendor/CatV2TON-modules/image_try_on_demo.py <副本>/
cp vendor/CatV2TON-modules/upscale.py <副本>/
cp vendor/CatV2TON-modules/EXPERIMENTS.md <副本>/
```

## 关键改动

- `pipeline.py`：关闭 MagViT VAE 的 tiled decode；`mask_pool_kernel` 参数化，默认 9（官方硬编码 11）。
- `cloth_masker.py`：`hull_mask` 支持限制凸包外扩范围，新增 `downward_closure` 按列裁到下摆，
  `cloth_agnostic_mask` 增加 `hull_max_expand`、`clip_hem`、`hem_margin`、`hem_min_bottom` 四个参数。
- `densepose.py`：`detectron2` / `densepose` 改为类内懒加载。

## 未包含的内容

- `densepose.vendored/`、`detectron2.vendored/`：体积与平台相关，需各自安装或重命名官方目录。
- `_hem_*.py`、`_sweep_kernel.py`、`_repaint_*.py`：调参期间的临时实验脚本。
- 模型权重：由 `demo/download_catvton_models.py` 下载。
