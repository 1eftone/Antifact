set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${ROOT_DIR}/experiments/01_first_order/run_eval.sh"
bash "${ROOT_DIR}/experiments/02_second_order_main/run_eval.sh"
bash "${ROOT_DIR}/experiments/03_ablation_study/run_eval.sh"
bash "${ROOT_DIR}/experiments/04_interpretability/run_analysis.sh"
