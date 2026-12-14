import argparse
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths


def parse_args():
    parser = argparse.ArgumentParser()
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
        "--best_root", type=str, default=paths.BEST_GEN_ROOT,
        help="the best candidates are copied to <best_root>/<last two components of --genImg_path>"
    )
    return parser.parse_args()


def canny(path, *resample):
    """Canny edges of the grayscale image at 512 x 512 (resample: as passed to PIL resize)."""
    return cv2.Canny(np.array(Image.open(path).convert("L").resize((512, 512), *resample)), 100, 200)


def main():
    args = parse_args()
    gen_img_folder = args.genImg_path
    with open(args.ann_path, 'r') as f:
        names = list(json.load(f).keys())

    parts = os.path.normpath(gen_img_folder).split(os.sep)
    dst_folder = os.path.join(args.best_root, parts[-2], parts[-1])
    os.makedirs(dst_folder, exist_ok=True)
    dst_files = os.listdir(dst_folder)
    gen_files = os.listdir(gen_img_folder)

    n_copied = n_stale = 0
    no_candidates = []
    for name in names:
        canny_edge_org = canny(os.path.join(args.img_folder, name), Image.LANCZOS)
        edge_pixels_org = np.count_nonzero(canny_edge_org)

        pattern = re.compile(rf"^{re.escape(os.path.splitext(name)[0])}_.+\.jpg$", re.IGNORECASE)
        matched_files = sorted(f for f in gen_files if pattern.match(f))
        if not matched_files:
            no_candidates.append(name)
            continue

        best_file = None
        best_overlap = -1.0
        for img_i in matched_files:
            canny_edge_gen = canny(os.path.join(gen_img_folder, img_i))
            overlap_area = np.count_nonzero(cv2.bitwise_and(canny_edge_org, canny_edge_gen))
            per_overlap = overlap_area / edge_pixels_org if edge_pixels_org != 0 else 0
            if per_overlap > best_overlap:
                best_overlap = per_overlap
                best_file = img_i

        shutil.copy(os.path.join(gen_img_folder, best_file), os.path.join(dst_folder, best_file))
        n_copied += 1
        print(f"Copied: {best_file} (overlap {best_overlap:.4f})")
        if any(f != best_file for f in dst_files if pattern.match(f)):
            n_stale += 1

    if no_candidates:
        shown = ", ".join(no_candidates[:10]) + (" ..." if len(no_candidates) > 10 else "")
        print(f"WARNING {len(no_candidates)} images have no candidate in {gen_img_folder}: {shown}")
    print(f"{n_copied} best candidates copied to {dst_folder}")
    if n_stale:
        print(f"WARNING {n_stale} images had another candidate in {dst_folder} before this run. The folder now holds two "
              f"files for them: remove the old ones or select into a new --best_root before evaluating.")


if __name__ == "__main__":
    main()
