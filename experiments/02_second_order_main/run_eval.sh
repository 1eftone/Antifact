set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python "${SCRIPT_DIR}/plot_main_results.py" \
  --out_csv "${ROOT_DIR}/results/csv/fig5_1_epochs_ge.csv" \
  --out_png "${ROOT_DIR}/results/figures/fig5_1_epochs_ge.png"
