"""Single-image virtual try-on demo for CatV2TON.

Given a person image and a garment image, produces the try-on result.

Usage:
    python image_try_on_demo.py --person person.jpg --cloth garment.jpg --output result.png

The person image is preprocessed on the fly (DensePose + SCHP), so no dataset
is required. This is a convenience wrapper around the official
`eval_image_try_on.py` inference logic for a single image pair.
"""

import argparse
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import cv2
import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
from PIL import Image, ImageFilter

from modules.cloth_masker import AutoMasker
from modules.densepose import densepose_to_rgb
from modules.pipeline import V2TONPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Single-image virtual try-on demo")
    parser.add_argument("--person", required=True, help="Path to the person image")
    parser.add_argument("--cloth", required=True, help="Path to the garment image")
    parser.add_argument("--output", default="tryon_result.png", help="Output image path")
    parser.add_argument(
        "--mask_type",
        default="upper",
        choices=["upper", "lower", "overall", "inner", "outer"],
        help="Which garment region to replace. upper=top, lower=bottom, overall=full body",
    )
    parser.add_argument(
        "--ckpt",
        default="256-128K",
        choices=["256-128K", "512-64K"],
        help="CatV2TON checkpoint. 256-128K fits 8GB VRAM; 512-64K is higher res but heavier.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=3.0)
    parser.add_argument(
        "--repaint",
        action="store_true",
        help="Blend the result with the original background",
    )
    parser.add_argument(
        "--repaint_blur",
        type=int,
        default=None,
        help="Gaussian blur radius for the repaint mask feathering. "
        "Defaults to h//100 (smaller/sharter than before). Set 0 to disable.",
    )
    return parser.parse_args()


def repaint(person, mask, result, use_gaussian_blur=True, blur_radius=None):
    # Resize person/mask to the result resolution (the VAE decodes at 4x the
    # latent size, so `result` is larger than the original inputs).
    person = person.resize(result.size, Image.LANCZOS)
    # NEAREST keeps the binary mask edges hard; LANCZOS would anti-alias them
    # and add an extra soft halo around the garment boundary.
    mask = mask.resize(result.size, Image.NEAREST)
    _, h = result.size
    if blur_radius is None:
        kernal_size = h // 100
    else:
        kernal_size = blur_radius
    if kernal_size % 2 == 0:
        kernal_size += 1
    if use_gaussian_blur and kernal_size > 1:
        mask = mask.filter(ImageFilter.GaussianBlur(kernal_size))
    person_np = np.array(person)
    result_np = np.array(result)
    mask_np = np.array(mask) / 255
    repaint_result = person_np * (1 - mask_np) + result_np * mask_np
    return Image.fromarray(repaint_result.astype(np.uint8))


@torch.no_grad()
def main():
    args = parse_args()

    # Resolve model paths (cached on disk).
    # Prefer the local base model (its large xet files are fetched from
    # ModelScope, since hf-mirror redirects them to a blocked CDN).
    local_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Models", "EasyAnimateV4-XL-2-InP")
    base_model_path = local_base if os.path.isdir(local_base) else snapshot_download("alibaba-pai/EasyAnimateV4-XL-2-InP")
    resume_path = snapshot_download("zhengchong/CatV2TON", allow_patterns=[f"{args.ckpt}/*"])
    catvton_ckpt_path = snapshot_download("zhengchong/CatVTON", allow_patterns=["DensePose/*", "SCHP/*"])

    height, width = (256, 192) if args.ckpt == "256-128K" else (512, 384)

    # --- Preprocess person image (DensePose + SCHP masks) ---
    print("Preprocessing person image (DensePose + SCHP)...")
    automasker = AutoMasker(
        densepose_ckpt=os.path.join(catvton_ckpt_path, "DensePose"),
        schp_ckpt=os.path.join(catvton_ckpt_path, "SCHP"),
        device="cuda",
    )
    person = Image.open(args.person).convert("RGB")
    conditions = automasker(person, mask_type=args.mask_type)
    mask = conditions["mask"].convert("RGB")
    pose = densepose_to_rgb(conditions["densepose"], colormap=cv2.COLORMAP_VIRIDIS)
    cloth = Image.open(args.cloth).convert("RGB")

    # --- Load pipeline ---
    print("Loading CatV2TON pipeline...")
    pipeline = V2TONPipeline(
        base_model_path=base_model_path,
        finetuned_model_path=os.path.join(resume_path, args.ckpt),
        torch_dtype=torch.bfloat16,
        device="cuda",
        load_pose=True,
    )

    # --- Preprocess to tensors (same as official eval) ---
    vae_processor = VaeImageProcessor(vae_scale_factor=8)
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=False,  # keep 3 channels; image_try_on's VAE expects RGB
    )
    # Keep the batch dim -> [B, C, F, H, W], matching image_try_on's expectation.
    person_t = vae_processor.preprocess(person, height, width).unsqueeze(2)
    cloth_t = vae_processor.preprocess(cloth, height, width).unsqueeze(2)
    pose_t = vae_processor.preprocess(pose, height, width).unsqueeze(2)
    mask_t = mask_processor.preprocess(mask, height, width).unsqueeze(2)

    # --- Inference ---
    print("Running inference...")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    results = pipeline.image_try_on(
        source_image=person_t,
        source_mask=mask_t,
        conditioned_image=cloth_t,
        pose_image=pose_t,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )
    result = results[0]

    if args.repaint:
        result = repaint(person, mask, result, blur_radius=args.repaint_blur)

    result.save(args.output)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
