import argparse
import os
import sys

import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from diffusers import DPMSolverMultistepScheduler
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths

NUM_DOWN_RESIDUALS = 9
SEEDS = [234, 42, 345, 675, 123, 456, 789, 101112, 131415, 161718]
NEGATIVE_PROMPT = "blurry, low quality, deformed, bad anatomy"


def _number(s):
    v = float(s)
    return int(v) if v.is_integer() else v


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", type=str, required=True, choices=["full", "mask_one", "keep_one"])
    parser.add_argument(
        "--paths", type=str, nargs="+", default=["4", "5", "6", "7", "8", "mid"],
        choices=["4", "5", "6", "7", "8", "mid"],
        help="condition paths to process, one after the other (mask_one / keep_one only)",
    )
    parser.add_argument("--sav_dir", type=str, required=True, help="output folder")
    parser.add_argument("--data_dir", type=str, default=paths.DATA_ROOT,
                        help="root that the image paths in --ann_file are relative to")
    parser.add_argument("--ann_file", type=str, default=paths.SIMPLE_BG_LIST,
                        help="list of <image path> <class id> <class name>")
    parser.add_argument("--num_samples", type=int, default=25, help="number of images taken from --ann_file")
    parser.add_argument("--nround", type=int, default=5, help="number of seeds per image (at most 10)")
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=_number, default=9)
    parser.add_argument(
        "--controlnet_scale", type=float, default=None,
        help="multiplier applied to the ControlNet residuals in every mode (default: no scaling). "
             "controlanal.py used 0.8 for the unmasked reference images and no scaling for the masked ones",
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def prepare_canny_image(image_path, low_threshold=100, high_threshold=200):
    """Canny edge map of the image at 1024 x 1024."""
    image = Image.open(image_path).convert("RGB").resize((1024, 1024))
    return cv2.Canny(np.array(image), low_threshold, high_threshold)


def prepare_controlnet_image(canny, device):
    """Edge map -> float tensor of shape (1, 3, H, W) in [0, 1]."""
    control_image = torch.from_numpy(canny.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    return control_image.repeat(1, 3, 1, 1).to(device, dtype=torch.float32)


def edit_residuals(mode, path, controlnet_cond_down, controlnet_cond_mid):
    """Apply one masking setting to the residuals of a single denoising step."""
    if mode == "keep_one":
        # keep only `path`, zero every other path
        for i in range(NUM_DOWN_RESIDUALS):
            if path == "mid" or i != int(path):
                controlnet_cond_down[i] = torch.zeros_like(controlnet_cond_down[i])
        if path != "mid":
            controlnet_cond_mid = torch.zeros_like(controlnet_cond_mid)
    elif mode == "mask_one":
        # zero only `path`
        if path == "mid":
            controlnet_cond_mid = torch.zeros_like(controlnet_cond_mid)
        else:
            controlnet_cond_down[int(path)] = torch.zeros_like(controlnet_cond_down[int(path)])
    return controlnet_cond_down, controlnet_cond_mid


def encode(pipe, prompt, device):
    """Last hidden states of both text encoders (1, 77, 2048) and the pooled embedding (1, 1280)."""
    text_inputs = pipe.tokenizer(prompt, padding="max_length", return_tensors="pt").to(device)
    text_inputs2 = pipe.tokenizer_2(prompt, padding="max_length", return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = pipe.text_encoder(**text_inputs).last_hidden_state
        pooled = pipe.text_encoder_2(**text_inputs2).text_embeds
        hidden2 = pipe.text_encoder_2(text_inputs2.input_ids)[1]
    return torch.cat([hidden, hidden2], dim=-1), pooled


def main():
    args = parse_args()
    device = args.device

    controlnet = ControlNetModel.from_pretrained("diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float32)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        torch_dtype=torch.float32,
        use_safetensors=True,
    )
    pipe.to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)

    # [orig_w, orig_h, crop_x, crop_y, target_w, target_h] for a 1024 x 1024 image
    time_ids = pipe._get_add_time_ids((1024, 1024), (0, 0), (1024, 1024), torch.float32, 1280).unsqueeze(0).to(device)

    os.makedirs(args.sav_dir, exist_ok=True)
    pairs = []
    with open(args.ann_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue  # skip malformed lines
            img_path = parts[0].replace("\\", "/")  # first column = image path
            label = parts[2]                         # third column = class name
            pairs.append((os.path.join(args.data_dir, img_path), 'A photo of a ' + label))

    guidance_scale = args.guidance_scale
    # the same scale in every mode, so that reference and masked images differ only by the masking
    controlnet_scale = args.controlnet_scale

    if args.mode == "full":
        settings = [(None, "nochange_")]
    else:
        settings = [(p, "change_" + p) for p in args.paths]

    num_samples = min(args.num_samples, len(pairs))
    for img_i in range(num_samples):
        image_path, prompt = pairs[img_i]
        print(f"Processing image {img_i+1}/{num_samples}: {image_path} with caption: {prompt}")

        combined_tokens, text_embeddings2 = encode(pipe, prompt, device)
        n_combined_tokens, _ = encode(pipe, NEGATIVE_PROMPT, device)

        control_tensor = prepare_controlnet_image(prepare_canny_image(image_path), device)

        if guidance_scale:
            assert not torch.isnan(n_combined_tokens).any()
            assert not torch.isnan(combined_tokens).any()
            combined_tokens = torch.cat([n_combined_tokens, combined_tokens])
        added_cond_kwargs = {"text_embeds": text_embeddings2, "time_ids": time_ids}

        for path, tag in settings:
            for trial in range(args.nround):
                pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
                generator = torch.manual_seed(SEEDS[trial])
                latents = torch.randn((1, 4, 128, 128), generator=generator, dtype=torch.float32).to(device)
                latents = latents * pipe.scheduler.init_noise_sigma

                for t in pipe.scheduler.timesteps:
                    latent_model_input = torch.cat([latents] * 2) if guidance_scale else latents
                    latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, timestep=t)

                    with torch.no_grad():
                        controlnet_cond_down, controlnet_cond_mid = controlnet(
                            latent_model_input,
                            t,
                            encoder_hidden_states=combined_tokens,
                            controlnet_cond=control_tensor,
                            return_dict=False,
                            added_cond_kwargs=added_cond_kwargs,
                        )

                    if controlnet_scale is not None:
                        controlnet_cond_down = [res * controlnet_scale for res in controlnet_cond_down]
                        controlnet_cond_mid *= controlnet_scale

                    controlnet_cond_down, controlnet_cond_mid = edit_residuals(
                        args.mode, path, controlnet_cond_down, controlnet_cond_mid
                    )

                    with torch.no_grad():
                        noise_pred = pipe.unet(
                            latent_model_input,
                            t,
                            encoder_hidden_states=combined_tokens,
                            down_block_additional_residuals=controlnet_cond_down,
                            mid_block_additional_residual=controlnet_cond_mid,
                            added_cond_kwargs=added_cond_kwargs,
                        ).sample
                    if guidance_scale:
                        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                    latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

                if args.mode == "full":
                    assert not torch.isnan(latents).any()
                    assert not torch.isinf(latents).any()

                with torch.no_grad():
                    image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
                image = (image / 2 + 0.5).clamp(0, 1).squeeze()
                image = (image.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
                name = f"g{guidance_scale}_Img{img_i}_swapped_output_{tag}-{trial}.png"
                Image.fromarray(image).save(os.path.join(args.sav_dir, name))


if __name__ == "__main__":
    main()
