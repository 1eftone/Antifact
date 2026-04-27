# CBRM Artifact

This artifact contains only the files needed for the paper claims listed below. Exploratory results that are not part of the paper are intentionally excluded.

## Included Claims

1. CBRM converges at epoch 18 while Recomb CNN+MLP fails.
2. First-order leakage setting: GE curves for MultiResNetSCA and CBRM.
3. Core ablations: Slot Attention vs generic set aggregation, removing Positional Encoding improves stability, and slot-layer depth.
4. Interpretability evidence: attention peak follows the target-byte slot, SNR/IG/attention peak alignment, and byte-to-slot routing maps.

## Layout

```text
.
+-- README.md
+-- requirements.txt
+-- run_all_evaluations.sh
+-- src/
|   +-- model/
|   +-- data/
|   +-- utils/
+-- experiments/
|   +-- 01_first_order/
|   +-- 02_second_order_main/
|   +-- 03_ablation_study/
|   +-- 04_interpretability/
+-- checkpoints/
+-- data/
+-- results/
    +-- csv/
    +-- figures/
    +-- logs/
```

## Experiments

| Directory | Paper content |
|---|---|
| `experiments/01_first_order/` | First-order GE curves for MultiResNetSCA and CBRM. |
| `experiments/02_second_order_main/` | CBRM epoch-18 convergence and Recomb CNN+MLP failure. |
| `experiments/03_ablation_study/` | Slot-vs-set, no-PE-vs-PE, and slot-layer ablations. |
| `experiments/04_interpretability/` | Attention peak following, SNR/IG/attention alignment, byte-to-slot heatmap and flow view. |

## Dataset Files

The dataset is not stored inside the artifact package. See `data/README.md`.

| Expected file | Used by |
|---|---|
| `data/Ascad_v2_dataset_extracted.h5` | Extracted version for CBRM experiments. |
| `data/ascadv2-extracted.h5` | Original 15000-point version for first-order and baseline experiments. |

## Checkpoints

| Purpose | Artifact path |
|---|---|
| First-order CBRM | `checkpoints/cbrm_first_order.pth` |
| Main CBRM, no PE | `checkpoints/cbrm_main_best.pth` |
| No-PE ablation | `checkpoints/cbrm_ablation_no_pe.pth` |

## Results

| Paper item | Artifact path |
|---|---|
| Main epoch-vs-GE claim | `results/csv/fig5_1_epochs_ge.csv`, `results/figures/fig5_1_epochs_ge.png` |
| First-order GE curves | `results/csv/ge_evolution_m2.csv`, `results/csv/ge_evolution_m5.csv`, `results/csv/ge_evolution_m6.csv`, `results/figures/ge_m*.png` |
| PE ablation across seeds | `results/csv/fig5_2_ablation_all_seeds.csv`, `results/figures/fig5_2_ablation_all_seeds.png` |
| Slot-vs-set ablation | `results/csv/fig5_2b_slot_vs_set.csv`, `results/figures/fig5_2b_slot_vs_set.png` |
| Slot-layer ablation | `results/csv/slot_layer_ablation_ge.csv`, `results/figures/slot_layer_ablation_ge.png` |
| Attention peak follows slot | `results/figures/interpretability/fig_attention_peak_follows_target_slot.png` |
| SNR/IG/attention alignment | `results/csv/interpretability/fig_snr_ig_attention_alignment_manifest.csv`, `results/figures/interpretability/fig_snr_ig_attention_alignment.png` |
| Byte-to-slot routing heatmap | `results/figures/interpretability/fig_byte_to_slot_routing_heatmap.png` |
| Byte-to-slot flow view | `results/figures/interpretability/fig_byte_to_slot_flow.png` |

## Reproduction Order

Run commands from the artifact root.

1. Install dependencies from `requirements.txt`.
2. Place ASCADv2 files as described in `data/README.md`.
3. Run `bash experiments/01_first_order/run_eval.sh`.
4. Run `bash experiments/02_second_order_main/run_eval.sh`.
5. Run `bash experiments/03_ablation_study/run_eval.sh`.
6. Run `bash experiments/04_interpretability/run_analysis.sh`.
7. Run `bash run_all_evaluations.sh` for the full packaged workflow.

## Packaging Notes

- All paths in this artifact are relative to the artifact root.
- Large external datasets are not committed.
- Representative CBRM checkpoints are included.
- Generated CSV files are stored in `results/csv/`.
- Rendered figures are stored in `results/figures/`.
- Verify logs used by plotting scripts are stored in `results/logs/`.
