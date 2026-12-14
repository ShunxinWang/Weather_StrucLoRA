set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=${SLW_DATA_ROOT:-$REPO/data}
LOG_DIR=${LOG_DIR:-$DATA_ROOT/logs/metrics}
WEATHERS=${WEATHERS:-"rainy cloudy snowy foggy"}
CONFIGS=${CONFIGS:-"wto wtSa wtC wtS wtSaC wtSaS wtSaCS"}
STRENGTHS=${STRENGTHS:-"0.45 0.5 0.55 0.6 0.65 0.7"}

run() { if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "$@"; echo; else "$@"; fi; }

for w in $WEATHERS; do
for c in $CONFIGS; do
for s in $STRENGTHS; do
  name=${c}_strength${s/./}
  run python "$REPO/weather_synthesis/pick_best_candidate.py" --genImg_path "$DATA_ROOT/gen_images/$w/$name"
  best="$DATA_ROOT/gen_images/best_gen_full/$w/$name"
  run python "$REPO/evaluation/cal_ssim.py"  --genImg_path "$best" --match prefix --output_path "${w}_ssim_$name"  --log_dir "$LOG_DIR"
  run python "$REPO/evaluation/cal_lpips.py" --genImg_path "$best" --match prefix --output_path "${w}_lpips_$name" --log_dir "$LOG_DIR"
done
done
done
