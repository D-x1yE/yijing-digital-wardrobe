# CatV2TON 本机调参版本改动记录

本项目的二维试衣可选 CatV2TON。它使用的是**本机独立副本**，相对官方源码做过生成质量调参，
因此结果与直接克隆官方仓库不同。本文件记录这些差异，供复现与验收时对照。

## 来源与基线

| 项 | 值 |
|---|---|
| 上游 | https://github.com/Zheng-Chong/CatV2TON |
| 基线提交 | `d8abdab`（2025-02-24，Update README.md） |
| 副本位置 | 仓库外独立目录，路径见 `demo/local_env.json` 的 `catvton_home` |
| 复查方式 | `git -C <副本> diff` 与 `git -C <副本> status --short` |

副本保留了上游 `.git`，因此下面的改动都能直接 diff 出来。

改动后的完整文件随本仓库提供一份快照，位于 [`vendor/CatV2TON-modules/`](../vendor/CatV2TON-modules/README.md)，
可直接覆盖到官方副本的同名路径，无需手工重做调参。

## 副本的 Git 状态

工作区共有 467 项未提交变更，构成如下：

| 类型 | 数量 | 说明 |
|---|---|---|
| 删除（` D`） | 423 | 全部位于 `densepose/` 与 `detectron2/` 下，两个目录被整体重命名为 `densepose.vendored/`、`detectron2.vendored/` |
| 修改（` M`） | 4 | 即下一节记录的四个官方文件 |
| 新增（`??`） | 40 | `image_try_on_demo.py`、`upscale.py`、`EXPERIMENTS.md`、两个 vendored 目录及实验脚本 |

因此 `git status` 会输出 400 多行，绝大部分是目录重命名带来的噪声。只看实质改动：

```bash
git -C <副本路径> diff -- modules/ eval_image_try_on.py
```

**不要对副本执行 `git checkout .`、`git reset --hard` 或 `git clean -fd`。**
那会还原全部调参并删掉 `*.vendored` 目录，之后 `densepose` 无法 import，试衣链路直接失效。

## 官方文件的修改

### `modules/pipeline.py`

1. **关闭 VAE tiled decode**（约 +8 行，构造函数末尾）

   ```python
   self.vae.use_tiling = False
   self.vae.use_tiling_decoder = False
   ```

   原因：512×384 输入时 latent 为 64×48，正好触发 `tile_latent_min_size`(48)，走 tiled decode。
   该路径用约 96px 线性 cross-fade 拼接重叠 tile（`blend_extent = tile_sample_min_size * tile_overlap_factor`），
   会明显糊掉纹理和衣物边缘。单帧解码无需 tiling。

2. **`mask_pool_kernel` 参数化**（inpaint mask 扩边核）

   ```python
   - source_mask = F.max_pool2d(source_mask.squeeze(2), kernel_size=11, stride=1, padding=5)
   + source_mask = F.max_pool2d(source_mask.squeeze(2), kernel_size=mask_pool_kernel,
   +                             stride=1, padding=mask_pool_kernel // 2)
   ```

   官方硬编码 11（向外扩 5px），本机改为参数、默认 **9**（外扩 4px）。
   核越大过渡带越宽越柔，越小边缘越贴轮廓。9 是在 5/7/9/11 四档同 seed 对比后选定的。

### `modules/cloth_masker.py`（改动最大，约 +89 行）

1. `hull_mask()` 新增 `max_expand` 与 `limit_area` 参数：限制凸包向外填充的范围，
   只在服装边界（`strong_mask_area` 膨胀后）内保留，避免凸包鼓进腿部与裆部。
2. 新增 `downward_closure()`：按每一列的最低前景像素生成下界，把掩码下边缘裁到实际下摆，
   防止凸包与 DensePose 膨胀把掩码推到腿部。
3. `cloth_agnostic_mask()` 新增四个参数：`hull_max_expand`、`clip_hem`、`hem_margin`（默认 40）、
   `hem_min_bottom`（默认 350），并在返回前按需裁切。

这几个改动针对的是「下摆与裤裆区域被过度掩码」的问题，配套实验脚本为副本里的 `_hem_*.py`。

### `modules/densepose.py`

把 `detectron2` / `densepose` 的 import 从模块顶层移进 `DensePose` 类的方法内（懒加载）。
这样在数据集已预计算 DensePose 的场景下，没有编译版 detectron2 也能 import 整个管线。
本机走 WSL 且 detectron2 可用，该改动不影响推理结果。

### `eval_image_try_on.py`

新增 `--skip_preprocess` 参数，跳过 DensePose / SCHP 预处理检查，用于数据集已含
`densepose_gray` 与 `agnostic-mask-new` 的情况。

## 新增文件

| 文件 | 作用 |
|---|---|
| `image_try_on_demo.py` | 单图试衣 CLI（官方无），支持 `--ckpt`、`--mask_type`、`--repaint` |
| `upscale.py` | Real-ESRGAN x4plus 超分，384×512 → 1536×2048 |
| `EXPERIMENTS.md` | 调参实验记录（VAE tiling、mask 核、羽化与 Poisson 的否决结论） |
| `densepose.vendored/`、`detectron2.vendored/` | 原 `densepose/`、`detectron2/` 目录重命名，避免被顶层 import 命中 |
| `_hem_*.py`、`_sweep_kernel.py`、`_repaint_*.py` | 调参期间的实验脚本 |

## 本项目侧如何接入

`demo/run_catvton.py` 直接调用 `modules.pipeline.V2TONPipeline.image_try_on`，不经过
`image_try_on_demo.py`（后者每次调用都会重建 pipeline，多视角时会重复加载模型）。

固定参数：

| 项 | 值 |
|---|---|
| checkpoint | `512-64K`（输出 384×512） |
| 输入尺寸 | 512×384 |
| 采样步数 | 30 |
| guidance scale | 3.0 |
| repaint | 不启用（保留模型原始输出，后处理交给下游） |
| mask_pool_kernel | 使用副本默认值 9 |

类别映射到 `AutoMasker` 的 `mask_type`：`upper` / `lower` / `overall` / `inner` / `outer`，
前端按所选模型展示其中适用的类别。

## 复现要点

- 必须运行在 WSL/Linux：`detectron2` 无官方 Windows 构建。
- `diffusers` 必须 < 0.33。0.36 移除了 `get_2d_rotary_pos_embed` 的 `output_type='np'` 兼容分支，
  会抛 `ValueError`（实测报错位置 `modules/pipeline.py` 的 `prepare_dit_added_args`）。
- 依赖目录 `/root/detectron2-src/projects/DensePose` 提供 `densepose` 包。
- 权重走 HuggingFace 缓存，`HF_HOME` 指向 Windows 侧的 `.cache/huggingface`（由 `env_config.py` 提供）。

## 实测记录

| 项 | 值 |
|---|---|
| 单图耗时 | 126.4 秒（含模型加载） |
| 显存峰值 | 4.90 GiB |
| 输出 | 384×512 PNG，约 253 KB |
| 环境 | `/root/miniconda/envs/catv2ton`，Python 3.10.22，torch 2.5.1+cu124，diffusers 0.32.2 |

对照：同机 FASHN VTON 1.5 为 60.9 秒 / 3.64 GiB。
