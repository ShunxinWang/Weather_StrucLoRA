import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, AutoencoderKL
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from blora_utils import BLOCKS, filter_lora, scale_lora


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt", type=str, required=True, help="B-LoRA prompt"
    )
    parser.add_argument(
        "--input_image", type=str,
        help="directory holding the input image; the first file returned by os.listdir() is used"
    )
    parser.add_argument(
        "--strength", type=float, required=True, help="img2img strength (0.45-0.7 in the paper)"
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="directory for the generated images; its last component also names the log <name>.txt"
    )
    parser.add_argument(
        "--structure_A", type=str, default=None, help="path for the structure LoRA (middle block)"
    )
    parser.add_argument(
        "--content_B_LoRA", type=str, default=None, help="path for the content B-LoRA"
    )
    parser.add_argument(
        "--style_B_LoRA", type=str, default=None, help="path for the style B-LoRA"
    )
    parser.add_argument(
        "--content_alpha", type=float, default=1., help="alpha parameter to scale the content B-LoRA weights"
    )
    parser.add_argument(
        "--style_alpha", type=float, default=1., help="alpha parameter to scale the style B-LoRA weights"
    )
    parser.add_argument(
        "--num_images_per_prompt", type=int, default=4, help="number of images per prompt"
    )
    parser.add_argument(
        "--log_dir", type=str, default=".", help="directory for the edge-overlap log (default: current directory)"
    )
    return parser.parse_args()


def load_block(pipeline, lora_path, block, alpha):
    """LoRA weights of one block, scaled by alpha; empty if no path is given."""
    if lora_path is None:
        return {}
    state_dict, _ = pipeline.lora_state_dict(lora_path)
    return scale_lora(filter_lora(state_dict, BLOCKS[block]), alpha)


def main():
    args = parse_args()
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0",
                                                                vae=vae,
                                                                torch_dtype=torch.float16).to("cuda")

    structure_A = load_block(pipeline, args.structure_A, 'structure_A', args.content_alpha)
    content_B_LoRA = load_block(pipeline, args.content_B_LoRA, 'content', args.content_alpha)
    style_B_LoRA = load_block(pipeline, args.style_B_LoRA, 'style', args.style_alpha)

    res_lora = {**structure_A, **content_B_LoRA, **style_B_LoRA}
    pipeline.load_lora_into_unet(res_lora, None, pipeline.unet)

    all_files = os.listdir(args.input_image)
    img = Image.open(os.path.join(args.input_image, all_files[0])).convert("RGB")
    img_resize = img.resize((1024, 1024), Image.LANCZOS)
    images = pipeline(args.prompt, image=img_resize, guidance_scale=9, strength=args.strength,
                      generator=torch.manual_seed(42), num_images_per_prompt=args.num_images_per_prompt,
                      num_inference_steps=30).images

    os.makedirs(args.output_path, exist_ok=True)

    max_value = 0
    result = []
    for i, img_i in enumerate(images):
        canny_edge_org = cv2.Canny(np.array(img_resize), 100, 200)
        canny_edge_gen = cv2.Canny(np.array(img_i), 100, 200)

        overlap = cv2.bitwise_and(canny_edge_org, canny_edge_gen)
        overlap_area = np.count_nonzero(overlap)
        edge_pixels_org = np.count_nonzero(canny_edge_org)
        per_overlap = overlap_area / edge_pixels_org if edge_pixels_org != 0 else 0
        if per_overlap > max_value:
            max_value = per_overlap
            best_img = i

        img_i.save(f'{args.output_path}/{all_files[0][:-4]}_{i}.jpg')

    result.append({
        "org_image": all_files[0],
        "gen_image": best_img,
        "edge_pixels_org": edge_pixels_org,
        "overlap_area": overlap_area,
        "overlap_ratio": per_overlap
    })
    df = pd.DataFrame(result)
    last_folder = os.path.basename(os.path.normpath(args.output_path))
    os.makedirs(args.log_dir, exist_ok=True)
    with open(os.path.join(args.log_dir, last_folder + ".txt"), "a") as f:
        f.write(df.to_string(header=False, index=False))
        f.write("\n")


if __name__ == '__main__':
    main()
