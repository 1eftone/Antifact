set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

python "${SCRIPT_DIR}/plot_ablations.py"
python "${SCRIPT_DIR}/plot_slot_vs_set.py"
python "${SCRIPT_DIR}/plot_slot_layer_ablation.py"
