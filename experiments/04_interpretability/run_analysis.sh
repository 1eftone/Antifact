set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

python experiments/04_interpretability/plot_attention_peak_following.py \
  --source_dir results/figures/interpretability/components \
  --out_png results/figures/interpretability/fig_attention_peak_follows_target_slot.png

python experiments/04_interpretability/plot_snr_ig_attention_alignment.py \
  --out_csv results/csv/interpretability/fig_snr_ig_attention_alignment_manifest.csv \
  --out_png results/figures/interpretability/fig_snr_ig_attention_alignment.png

