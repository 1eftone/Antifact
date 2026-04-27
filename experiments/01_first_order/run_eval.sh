#!/bin/bash

# ==============================================================================
# MultiResNetSCA Full Training Pipeline Script
# ==============================================================================
# This script sequentially trains MultiResNetSCA-1, MultiResNetSCA-2, and MultiSetTransformerSCA-3
# models and performs the Guessing Entropy (GE) Attack Evaluation continuously.
# Dataset: ascadv2-extracted.h5
# ==============================================================================

set -e

# Default dataset path
DATASET_PATH="data/ascadv2-extracted.h5"
AUGMENT_ARG=""

# Parse arguments for dataset path and --augment flag
for arg in "$@"; do
    if [ "$arg" == "--augment" ]; then
        AUGMENT_ARG="--augment"
    elif [[ "$arg" == *.h5 ]]; then
        DATASET_PATH="$arg"
    fi
done

if [ ! -f "$DATASET_PATH" ]; then
    echo " Error: Dataset file not found at $DATASET_PATH!"
    echo "Usage: ./run_experiments.sh [/path/to/ascadv2-extracted.h5] [--augment]"
    exit 1
fi

echo "============================================================"
echo " Starting Full ASSNI MultiResNetSCA Pipeline"
echo " Dataset: $DATASET_PATH"
if [ -n "$AUGMENT_ARG" ]; then
    echo "  Data Augmentation (Random Shift) is ENABLED."
else
    echo "  Data Augmentation is DISABLED."
fi
echo "============================================================"

# # ------------------------------------------------------------------------------
# # 1. MultiResNetSCA-1 (34 Branches)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 1/16] Training MultiResNetSCA-1 (34 Branches)"
# echo "   Max Epochs: 15"
# python train_eval.py --mode train --model_type 1 --epochs 15 --dataset "$DATASET_PATH" --checkpoint best_m1.pth $AUGMENT_ARG

# echo ""
# echo " [Step 2/16] Evaluating Attack for MultiResNetSCA-1"
# python train_eval.py --mode attack --model_type 1 --dataset "$DATASET_PATH" --checkpoint best_m1.pth

# # ------------------------------------------------------------------------------
# # 2. MultiResNetSCA-2 (18 Branches)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 3/16] Training MultiResNetSCA-2 (18 Branches)"
# echo "   Max Epochs: 18"
# python train_eval.py --mode train --model_type 2 --epochs 18 --dataset "$DATASET_PATH" --checkpoint best_m2.pth $AUGMENT_ARG

# echo ""
# echo " [Step 4/16] Evaluating Attack for MultiResNetSCA-2"
# python train_eval.py --mode attack --model_type 2 --dataset "$DATASET_PATH" --checkpoint best_m2.pth

# # ------------------------------------------------------------------------------
# # 3. MultiSetTransformerSCA-3 (SAB, No PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 5/16] Training MultiSetTransformerSCA-3 (18 Branches, SetTransformer, No PE)"
# echo "   Max Epochs: 18"
# python train_eval.py --mode train --model_type 3 --epochs 18 --dataset "$DATASET_PATH" --checkpoint best_m3.pth $AUGMENT_ARG

# echo ""
# echo " [Step 6/16] Evaluating Attack for MultiSetTransformerSCA-3"
# python train_eval.py --mode attack --model_type 3 --dataset "$DATASET_PATH" --checkpoint best_m3.pth

# # ------------------------------------------------------------------------------
# # 4. MultiSetTransformerSCA-4 (SAB + PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 7/16] Training MultiSetTransformerSCA-4 (SetTransformer + PositionalEncoding)"
# echo "   Max Epochs: 18"
# python train_eval.py --mode train --model_type 4 --epochs 18 --dataset "$DATASET_PATH" --checkpoint best_m4.pth $AUGMENT_ARG

# echo ""
# echo " [Step 8/16] Evaluating Attack for MultiSetTransformerSCA-4"
# python train_eval.py --mode attack --model_type 4 --dataset "$DATASET_PATH" --checkpoint best_m4.pth

# # ------------------------------------------------------------------------------
# # 5. MultiSetTransformerSCA-5 (Direct PMA, No PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 9/16] Training MultiSetTransformerSCA-5 (Direct PMA, No SAB, No PE)"
# echo "   Max Epochs: 18"
# python train_eval.py --mode train --model_type 5 --epochs 18 --dataset "$DATASET_PATH" --checkpoint best_m5.pth $AUGMENT_ARG

# echo ""
# echo " [Step 10/16] Evaluating Attack for MultiSetTransformerSCA-5"
# python train_eval.py --mode attack --model_type 5 --dataset "$DATASET_PATH" --checkpoint best_m5.pth

# # ------------------------------------------------------------------------------
# # 6. MultiSetTransformerSCA-6 (Direct PMA + PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 11/16] Training MultiSetTransformerSCA-6 (Direct PMA, No SAB, WITH PE)"
# echo "   Max Epochs: 18"
# python train_eval.py --mode train --model_type 6 --epochs 18 --dataset "$DATASET_PATH" --checkpoint best_m6.pth $AUGMENT_ARG

# echo ""
# echo " [Step 12/16] Evaluating Attack for MultiSetTransformerSCA-6"
# python train_eval.py --mode attack --model_type 6 --dataset "$DATASET_PATH" --checkpoint best_m6.pth

# # ------------------------------------------------------------------------------
# # 7. MultiSetTransformerSCA-7 (34-branch, Direct PMA, No PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 13/16] Training MultiSetTransformerSCA-7 (34-branch, Direct PMA, No PE)"
# echo "   Max Epochs: 15"
# python train_eval.py --mode train --model_type 7 --epochs 15 --dataset "$DATASET_PATH" --checkpoint best_m7.pth $AUGMENT_ARG

# echo ""
# echo " [Step 14/16] Evaluating Attack for MultiSetTransformerSCA-7"
# python train_eval.py --mode attack --model_type 7 --dataset "$DATASET_PATH" --checkpoint best_m7.pth

# # ------------------------------------------------------------------------------
# # 8. MultiSetTransformerSCA-8 (34-branch, Direct PMA + PE)
# # ------------------------------------------------------------------------------
# echo ""
# echo " [Step 15/18] Training MultiSetTransformerSCA-8 (34-branch, Direct PMA, WITH PE)"
# echo "   Max Epochs: 15"
# python train_eval.py --mode train --model_type 8 --epochs 15 --dataset "$DATASET_PATH" --checkpoint best_m8.pth $AUGMENT_ARG

# echo ""
# echo " [Step 16/18] Evaluating Attack for MultiSetTransformerSCA-8"
# python train_eval.py --mode attack --model_type 8 --dataset "$DATASET_PATH" --checkpoint best_m8.pth

# ------------------------------------------------------------------------------
# 9. MultiSetTransformerSCA-9 (End-to-End Scheme-Aware: FiLM + XOR Deconvolution)
# ------------------------------------------------------------------------------
echo ""
echo " [Step 17/18] Training MultiSetTransformerSCA-9 (E2E Scheme-Aware FiLM+XORConv)"
echo "   Max Epochs: 25"
python train_eval.py --mode train --model_type 9 --epochs 25 --dataset "$DATASET_PATH" --checkpoint best_m9.pth $AUGMENT_ARG
#python train_eval.py --mode train --model_type 9 --epochs 100 --dataset "$DATASET_PATH" --checkpoint best_m9.pth $AUGMENT_ARG --no_aux_loss


echo ""
echo " [Step 18/18] Evaluating Attack for MultiSetTransformerSCA-9"
python train_eval.py --mode attack --model_type 9 --dataset "$DATASET_PATH" --checkpoint best_m9.pth

echo ""
echo " All Experiments Completed Successfully!"
echo "   - Training logs saved to: train_model{1..9}_epoch.log"
echo "   - Guessing Entropy Data saved to: ge_evolution_m{1..9}.csv"
