# 图像质量调优实验记录

记录 CatV2TON 单图试穿在**清晰度 / 边缘处理**上的实验过程与结论，供后续复现与避免重复试错。

## 环境与固定配置

- WSL2 Ubuntu 24.04，conda env `catv2ton`（Python 3.10，torch 2.5.1+cu124）
- 生成：`image_try_on_demo.py`，ckpt `512-64K`，输出 384×512，seed=42，30 步
- 超分：`upscale.py`（Real-ESRGAN x4plus，4×，384×512 → 1536×2048）

---

## 实验一：VAE tiled decode 导致边缘发虚（上次，约 11/04）

**现象**：512×384 输入经 MagViT VAE 后 latent 为 64×48，触发 `tile_latent_min_size`(48)，走 tiled decode 路径。该路径用约 96px 的线性 cross-fade（`blend_extent = tile_sample_min_size * tile_overlap_factor`）拼接重叠 tile，明显把纹理和衣物边缘糊掉。

**改动**（`modules/pipeline.py` `V2TONPipeline.__init__`）：
```python
self.vae.use_tiling = False
self.vae.use_tiling_decoder = False
```

**结论**：单帧解码无需 tiling，关闭后边缘/纹理明显更清晰。

**产物**：`result_512_new.png`（384×512）→ `result_512_new_4x.png`（1536×2048）。

---

## 实验二：inpaint mask 扩边 kernel 调优（本次，11/18）

**背景**：`modules/pipeline.py::image_try_on` 里对 mask 做 `F.max_pool2d`，把 inpaint 区域向外扩一圈，kernel 越大过渡带越宽（越柔），越小边缘越贴轮廓（越锐）。

**过程**：对 `mask_pool_kernel` ∈ {5, 7, 9, 11}（padding = kernel//2，即扩边 2/3/4/5 px）同 seed 各跑一版，产物 `sweep_k*.png` + `sweep_grid.png`。

**结论**：取 **k9**（扩边 4px）。

**坑**：kernel 必须为奇数。偶数核（如用户初试的 10）在对称 padding 下输出尺寸变成 `H+1`，与 `source_image` 广播失败（RuntimeError）。已把 kernel 抽成 `image_try_on(..., mask_pool_kernel=9)` 参数。

---

## 实验三：后处理边缘羽化 / Poisson 混合（本次，均被否决）

**背景**：ESRGAN 超分会把生成结果与背景的硬接缝放大成白边/锯齿，试图在后处理消除接缝。

| 方案 | 做法 | 结果 |
|------|------|------|
| 高斯羽化 | `--repaint_blur` 调大（9，再 7） | 边缘过渡变软，但**衣物边缘一起被糊掉**，清晰度下降 → 否决 |
| Poisson 混合 | `cv2.seamlessClone` NORMAL_CLONE（`_repaint_seamless.py`） | 边缘更糊 + 可能偏色，**更差** → 否决 |

**根本原因**：mask 一旦模糊，等于把衣物最外层一圈像素与背景做宽过渡平均，边缘高频细节被抹平；Poisson 大区域也引入颜色漂移。

---

## 最终方案

**k9 + 默认 `repaint()`（blur = `h//100` ≈ 5）+ Real-ESRGAN 4× 超分。**

产物：

- `result_512_k9.png`（384×512）
- `result_512_k9_4x.png`（1536×2048）

代码状态：`mask_pool_kernel=9` 为 `image_try_on` 默认值；`repaint()` 保持高斯羽化默认档；`upscale.py` 保持不变。
