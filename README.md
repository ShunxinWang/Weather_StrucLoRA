# Structure-preserving Low-Rank Adaptation for Weather Synthesis （S. Wang, et al., ECCVW 2026）



## Setup
```bash
# in a Python 3.11 environment, e.g. `uv venv --seed -p 3.11 && source .venv/bin/activate` or `conda create -n slw python=3.11`
pip install -r requirements.txt
```

- Downloading weights: `stabilityai/stable-diffusion-xl-base-1.0`, `madebyollin/sdxl-vae-fp16-fix`, `diffusers/controlnet-canny-sdxl-1.0` and the LPIPS VGG weights. 


## Data layout

Small metadata files are in `data/`. Large data are read from `DATA_ROOT`, which defaults to `data/` and is set with `SLW_DATA_ROOT`. The folder names are those of the original working folder, so the original data can be used directly:

```bash
export SLW_DATA_ROOT=/path/to/B-LoRA
```

```
$SLW_DATA_ROOT/
├── simple_bg/<class>/<image>.jpg          Caltech-256 images listed in data/simple_bg_list.txt
├── haztruck/data/images_full/<n>.png      haztruck source images, the keys of data/full_label.json
├── haz_truck_reorg/v<i>/<n>.png           one folder per image 
├── haztruckLoRA/v<i>/                     LoRA of image i 
└── gen_images/
    ├── <weather>/<setting>_strength<xx>/<n>_<j>.jpg                 4 candidates per image 
    └── best_gen_full/<weather>/<setting>_strength<xx>/<n>_<j>.jpg   best candidate
```

- `<i>` is the position of the image in `data/full_label.json`. 
- `<xx>` is the strength without the dot: 0.45 gives `045`, 0.7 gives `07`.
- `<setting>` is one of `wto`, `wtSa`, `wtC`, `wtS`, `wtSaC`, `wtSaS`, `wtSaCS`: `wt` followed by the LoRAs that are loaded, `o` for none. The tags are the names used in the original runs. Their meaning is inferred from the argument names (`Sa` = `structure_A`, `C` = `content`, `S` = `style`).
- `<weather>` is `rainy`, `cloudy`, `snowy` or `foggy`: the word used in the prompt `realistic in <weather> weather`.


## ControlNet block analysis

SDXL with the Canny ControlNet generates each of the 25 images in `data/simple_bg_list.txt` from the prompt `A photo of a <class name>` and the Canny edges of the image. One ControlNet condition path is zeroed, or all but one.

```bash
S=controlnet_block_analysis

python $S/controlnet_condition_masking.py --mode full     --sav_dir $SLW_DATA_ROOT/full

python $S/controlnet_condition_masking.py --mode mask_one --sav_dir $SLW_DATA_ROOT/cn_mask_one

python $S/controlnet_condition_masking.py --mode keep_one --sav_dir $SLW_DATA_ROOT/cn_keep_one

```

## Structure LoRA training

One LoRA is trained per source image with the DreamBooth reconstruction objective. A single run trains the three blocks of SDXL. No ControlNet is involved.

```bash
# one instance folder per image: $SLW_DATA_ROOT/haz_truck_reorg/v<i>
python structure_lora_training/prepare_instance_dirs.py

# one LoRA per image: $SLW_DATA_ROOT/haztruckLoRA/v<i>
bash scripts/train_loras.sh              
FIRST=0 LAST=9 bash scripts/train_loras.sh
```

## Weather synthesis

```bash
i=0
python weather_synthesis/i2i_weather.py \
  --prompt "realistic in rainy weather" \
  --input_image $SLW_DATA_ROOT/haz_truck_reorg/v$i \
  --strength 0.7 \
  --structure_A $SLW_DATA_ROOT/haztruckLoRA/v$i \
  --output_path $SLW_DATA_ROOT/gen_images/rainy/wtSa_strength07 \
  --log_dir $SLW_DATA_ROOT/logs/edge_overlap/rainy
```

- `--input_image` is the folder that holds the image, not the image file.
- The prompt template of the paper is `realistic in [rainy/cloudy/snowy/foggy] weather`.
- The script appends one row per image to `<log_dir>/<last part of output_path>.txt`: image name, index of the candidate with the largest Canny edge overlap, and edge statistics.


```bash
bash scripts/run_i2i_grid.sh
WEATHERS="rainy" CONFIGS="wto wtSa" STRENGTHS="0.7" bash scripts/run_i2i_grid.sh 
```

## Evaluation

```bash
G=$SLW_DATA_ROOT/gen_images

# keep the candidate with the largest edge overlap
python weather_synthesis/pick_best_candidate.py --genImg_path $G/rainy/wtSa_strength07

# SSIM and LPIPS against the source images 
python evaluation/cal_ssim.py  --genImg_path $G/best_gen_full/rainy/wtSa_strength07 --match prefix \
  --output_path rainy_ssim_wtSa_strength07 --log_dir $SLW_DATA_ROOT/logs/metrics

python evaluation/cal_lpips.py --genImg_path $G/best_gen_full/rainy/wtSa_strength07 --match prefix \
  --output_path rainy_lpips_wtSa_strength07 --log_dir $SLW_DATA_ROOT/logs/metrics
```

- All 174 images of `data/full_label.json` are scored. Both scripts stop before scoring if one of them has no generated image.







## Third-party code
Codes are build on [B-LoRA](https://github.com/yardenfren1996/B-LoRA) (Frenkel et al., ECCV 2024) and SDXL.

`blora_utils.py`, the training script and the inference script `weather_synthesis/i2i_weather.py` derive from B-LoRA (MIT licence, see `LICENSE-B-LoRA`). The training script also carries the Apache-2.0 header of the diffusers DreamBooth example it descends from.
