set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=${SLW_DATA_ROOT:-$REPO/data}
LOG_DIR=${LOG_DIR:-$DATA_ROOT/logs/edge_overlap}
WEATHERS=${WEATHERS:-"rainy cloudy snowy foggy"}
CONFIGS=${CONFIGS:-"wto wtSa wtC wtS wtSaC wtSaS wtSaCS"}
STRENGTHS=${STRENGTHS:-"0.45 0.5 0.55 0.6 0.65 0.7"}
FIRST=${FIRST:-0}
LAST=${LAST:-173}

run() { if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "$@"; echo; else "$@"; fi; }

for w in $WEATHERS; do
for c in $CONFIGS; do
for s in $STRENGTHS; do
for i in $(seq "$FIRST" "$LAST"); do
  lora="$DATA_ROOT/haztruckLoRA/v$i"
  loras=()
  case "$c" in
    wto)    ;;                                                                              # no LoRA
    wtSa)   loras=(--structure_A "$lora") ;;                                                # structure
    wtC)    loras=(--content_B_LoRA "$lora") ;;                                             # content
    wtS)    loras=(--style_B_LoRA "$lora") ;;                                               # style
    wtSaC)  loras=(--structure_A "$lora" --content_B_LoRA "$lora") ;;                       # structure + content
    wtSaS)  loras=(--structure_A "$lora" --style_B_LoRA "$lora") ;;                         # structure + style
    wtSaCS) loras=(--structure_A "$lora" --content_B_LoRA "$lora" --style_B_LoRA "$lora") ;; # structure + content + style
    *) echo "unknown setting: $c" >&2; exit 1 ;;
  esac
  run python "$REPO/weather_synthesis/i2i_weather.py" \
    --prompt "realistic in $w weather" \
    --input_image "$DATA_ROOT/haz_truck_reorg/v$i" \
    --strength "$s" \
    --output_path "$DATA_ROOT/gen_images/$w/${c}_strength${s/./}" \
    --log_dir "$LOG_DIR/$w" \
    ${loras[@]+"${loras[@]}"}
done
done
done
done
