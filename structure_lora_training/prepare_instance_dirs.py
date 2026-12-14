import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths


parser = argparse.ArgumentParser()
parser.add_argument("--ann_path", type=str, default=paths.FULL_LABEL_JSON, help="full_label.json (its keys are the source image names)")
parser.add_argument("--img_folder", type=str, default=paths.HAZTRUCK_IMAGES, help="folder with the source images")
parser.add_argument("--out_dir", type=str, default=paths.INSTANCE_DIRS, help="where the v<i> folders are created")
args = parser.parse_args()

ann_path = args.ann_path
img_folder = args.img_folder

with open(ann_path, 'r') as f:
    new_labels = json.load(f)

for i, filename in enumerate(new_labels.keys()):
    input_image = os.path.join(img_folder, filename)

    # Create folder for this image
    output_folder = os.path.join(args.out_dir, f"v{i}")
    os.makedirs(output_folder, exist_ok=True)

    # Destination path
    output_path = os.path.join(output_folder, filename)

    # Copy image (use shutil.move if you want to move instead)
    shutil.copy(input_image, output_path)

    print(f"Saved {filename} to {output_folder}")


