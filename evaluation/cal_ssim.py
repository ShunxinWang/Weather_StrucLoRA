import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths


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


def find_generated(names, gen_img_folder, match):
    """Generated file of every source image; stops with an error if any is missing."""
    found, missing = {}, []
    listing = os.listdir(gen_img_folder) if match == "prefix" else None
    for name in names:
        if match == "prefix":
            pattern = re.compile(rf"^{re.escape(os.path.splitext(name)[0])}_.+\.jpg$", re.IGNORECASE)
            matched_files = [f for f in listing if pattern.match(f)]
            gen_file = matched_files[0] if matched_files else None
        else:
            gen_file = name if os.path.isfile(os.path.join(gen_img_folder, name)) else None
        if gen_file is None:
            missing.append(name)
        else:
            found[name] = os.path.join(gen_img_folder, gen_file)
    if missing:
        sys.exit(f"ERROR {len(missing)} of {len(names)} images have no generated image in {gen_img_folder}: "
                 + ", ".join(missing))
    return found


def main():
    args = parse_args()
    with open(args.ann_path, 'r') as f:
        names = list(json.load(f).keys())
    generated = find_generated(names, args.genImg_path, args.match)

    result = []
    for name in names:
        img = Image.open(os.path.join(args.img_folder, name)).convert("L").resize((1024, 1024), Image.LANCZOS)
        gen_img = Image.open(generated[name]).convert("L").resize((1024, 1024), Image.LANCZOS)
        print(name)
        ssim_score, _ = ssim(np.array(gen_img), np.array(img), full=True)
        result.append({"org_image": name, "ssim": ssim_score})

    df = pd.DataFrame(result)
    last_folder = os.path.basename(os.path.normpath(args.output_path))
    os.makedirs(args.log_dir, exist_ok=True)
    with open(os.path.join(args.log_dir, last_folder + ".txt"), "a") as f:
        f.write(df.to_string(header=False, index=False))
        f.write("\n")
    print(f"{len(result)} images scored, mean SSIM {df['ssim'].mean():.4f}")


if __name__ == "__main__":
    main()
