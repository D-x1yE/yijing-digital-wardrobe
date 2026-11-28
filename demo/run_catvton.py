"""CatV2TON 二维试衣执行器（WSL catv2ton 环境）；命令行接口与 run_fashn.py 一致。

用法（在 WSL 内执行）：
  /root/miniconda/envs/catv2ton/bin/python run_catvton.py \
      <人物图目录> <服装图> <输出目录> <category> <seed> <photo_type>

category 取值 tops / bottoms / one-pieces，映射 CatV2TON 的 upper / lower / overall。
photo_type 仅为接口兼容而接收，CatV2TON 不区分平铺商品图与真人穿着图。

本机 CatV2TON 副本是做过质量调参的版本（关闭 VAE tiling、mask 池化核 9、下摆裁切），
结果与官方默认不同，改动清单见 docs/CATV2TON_CHANGES.md。
"""
import json
import os
import sys
import time
from pathlib import Path

from env_config import CONFIG, local_path

os.environ.setdefault('HF_HOME', local_path('hf_cache', 'wsl'))
os.environ.setdefault('HF_ENDPOINT', CONFIG['hf_endpoint'])
os.environ['HF_HUB_DISABLE_XET'] = '1'

CATVTON_HOME = Path(os.environ.get('CATVTON_HOME') or local_path('catvton_home', 'wsl')).resolve()
CHECKPOINT = os.environ.get('CATVTON_CKPT', '512-64K')
MASK_TYPES = {
    'tops': 'upper', 'bottoms': 'lower', 'one-pieces': 'overall',
    'upper': 'upper', 'lower': 'lower', 'overall': 'overall',
    'inner': 'inner', 'outer': 'outer',
}
RESOLUTION = {'256-128K': (256, 192), '512-64K': (512, 384)}

_args = sys.argv[1:7]
if len(_args) == 6:
    SOURCE_DIR = Path(_args[0]).resolve()
    GARMENT_PATH = Path(_args[1]).resolve()
    OUT_DIR = Path(_args[2]).resolve()
    CATEGORY, SEED, PHOTO_TYPE = _args[3], _args[4], _args[5]
else:
    SOURCE_DIR = GARMENT_PATH = OUT_DIR = None
    CATEGORY = SEED = PHOTO_TYPE = None


def main():
    if SOURCE_DIR is None:
        raise SystemExit(__doc__)
    if CATEGORY not in MASK_TYPES:
        raise ValueError('无效的衣服类别')

    sys.path.insert(0, str(CATVTON_HOME))
    os.chdir(CATVTON_HOME)

    import cv2
    import torch
    from diffusers.image_processor import VaeImageProcessor
    from huggingface_hub import snapshot_download
    from PIL import Image

    from modules.cloth_masker import AutoMasker
    from modules.densepose import densepose_to_rgb
    from modules.pipeline import V2TONPipeline

    torch.set_num_threads(4)
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(SOURCE_DIR.glob('*.png'))
    if not 1 <= len(images) <= 4:
        raise ValueError('人物视图数量需为 1-4 张，实际 %d' % len(images))

    base_model = CATVTON_HOME / 'Models' / 'EasyAnimateV4-XL-2-InP'
    if not base_model.is_dir():
        raise FileNotFoundError('缺少 EasyAnimate 基础模型：' + str(base_model))
    finetuned = Path(snapshot_download('zhengchong/CatV2TON', allow_patterns=[CHECKPOINT + '/*'])) / CHECKPOINT
    catvton_ckpt = snapshot_download('zhengchong/CatVTON', allow_patterns=['DensePose/*', 'SCHP/*'])

    print('STAGE: 加载掩码模型', flush=True)
    automasker = AutoMasker(
        densepose_ckpt=os.path.join(catvton_ckpt, 'DensePose'),
        schp_ckpt=os.path.join(catvton_ckpt, 'SCHP'),
        device='cuda',
    )

    print('STAGE: 加载 CatV2TON 管线', flush=True)
    pipeline = V2TONPipeline(
        base_model_path=str(base_model),
        finetuned_model_path=str(finetuned),
        torch_dtype=torch.bfloat16,
        device='cuda',
        load_pose=True,
    )

    height, width = RESOLUTION[CHECKPOINT]
    vae_processor = VaeImageProcessor(vae_scale_factor=8)
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=False
    )
    mask_type = MASK_TYPES[CATEGORY]

    for index, person_path in enumerate(images):
        print('STAGE: CatV2TON 视角 %d/%d' % (index + 1, len(images)), flush=True)
        person = Image.open(person_path).convert('RGB')
        cloth = Image.open(GARMENT_PATH).convert('RGB')

        conditions = automasker(person, mask_type=mask_type)
        mask = conditions['mask'].convert('RGB')
        pose = densepose_to_rgb(conditions['densepose'], colormap=cv2.COLORMAP_VIRIDIS)

        person_t = vae_processor.preprocess(person, height, width).unsqueeze(2)
        cloth_t = vae_processor.preprocess(cloth, height, width).unsqueeze(2)
        pose_t = vae_processor.preprocess(pose, height, width).unsqueeze(2)
        mask_t = mask_processor.preprocess(mask, height, width).unsqueeze(2)

        generator = torch.Generator(device='cuda').manual_seed(int(SEED) + index)
        results = pipeline.image_try_on(
            source_image=person_t,
            source_mask=mask_t,
            conditioned_image=cloth_t,
            pose_image=pose_t,
            num_inference_steps=30,
            guidance_scale=3.0,
            generator=generator,
        )
        results[0].save(OUT_DIR / ('%02d.png' % index))

    (OUT_DIR / 'catvton.json').write_text(
        json.dumps({
            'model': 'zhengchong/CatV2TON',
            'checkpoint': CHECKPOINT,
            'mask_type': mask_type,
            'views': len(images),
            'seconds': time.time() - started,
            'gpu_peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30,
            'seed': int(SEED),
            'category': CATEGORY,
        }, ensure_ascii=False),
        encoding='utf8',
    )
    print('CatV2TON 完成', flush=True)


if __name__ == '__main__':
    main()
