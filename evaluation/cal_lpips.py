import argparse
import json
import os
import sys

import lpips
import pandas as pd
import torchvision.transforms as T
from PIL import Image

# the repository root holds blora_utils.py and paths.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from cal_ssim import find_generated


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="only its last component is used: the scores are appended to <log_dir>/<last component>.txt"
    )
    parser.add_argument(
        "--genImg_path", type=str, required=True, help="path to the generated images"
    )
    parser.add_argument(
        "--ann_path", type=str, default=paths.FULL_LABEL_JSON, help="full_label.json (its keys are the source image names)"
    )
    parser.add_argument(
        "--img_folder", type=str, default=paths.HAZTRUCK_IMAGES, help="folder with the source images"
    )
    parser.add_argument(
        "--match", type=str, default="same_name", choices=["same_name", "prefix"],
        help="same_name: the generated image has the name of the source image (e.g. 10.png). "
             "prefix: use the first file named <stem>_*.jpg (e.g. 10_2.jpg)"
    )
    parser.add_argument(
        "--log_dir", type=str, default=".", help="directory for the result file (default: current directory)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.ann_path, 'r') as f:
        names = list(json.load(f).keys())
    generated = find_generated(names, args.genImg_path, args.match)

    loss_fn = lpips.LPIPS(net='vgg')
    to_tensor = T.Compose([T.Resize((256, 256)), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])

    result = []
    for name in names:
        img = Image.open(os.path.join(args.img_folder, name)).convert("RGB").resize((1024, 1024), Image.LANCZOS)
        gen_img = Image.open(generated[name]).convert("RGB").resize((1024, 1024), Image.LANCZOS)
        d = loss_fn(to_tensor(img).unsqueeze(0), to_tensor(gen_img).unsqueeze(0))
        print(name)
        result.append({"org_image": name, "lpips": d.item()})

    df = pd.DataFrame(result)
    last_folder = os.path.basename(os.path.normpath(args.output_path))
    os.makedirs(args.log_dir, exist_ok=True)
    with open(os.path.join(args.log_dir, last_folder + ".txt"), "a") as f:
        f.write(df.to_string(header=False, index=False))
        f.write("\n")
    print(f"{len(result)} images scored, mean LPIPS {df['lpips'].mean():.4f}")


if __name__ == "__main__":
    main()
