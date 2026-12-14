set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=${SLW_DATA_ROOT:-$REPO/data}
FIRST=${FIRST:-0}
LAST=${LAST:-173}

run() { if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "$@"; echo; else "$@"; fi; }

for i in $(seq "$FIRST" "$LAST"); do
  run accelerate launch "$REPO/structure_lora_training/train_dreambooth_structure_lora_sdxl.py" \
    --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \
    --instance_data_dir="$DATA_ROOT/haz_truck_reorg/v$i" \
    --output_dir="$DATA_ROOT/haztruckLoRA/v$i" \
    --instance_prompt="A photo of [v$i]" \
    --resolution=1024 \
    --rank=64 \
    --train_batch_size=1 \
    --learning_rate=5e-5 \
    --lr_scheduler="constant" \
    --lr_warmup_steps=0 \
    --max_train_steps=1000 \
    --checkpointing_steps=500 \
    --seed="0" \
    --gradient_checkpointing \
    --use_8bit_adam \
    --mixed_precision="fp16"
done
