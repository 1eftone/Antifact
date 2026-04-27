import os
import time
import numpy as np
import torch
import torch.nn as nn
import argparse

import sys
sys.path.append('../')

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# 
from utils.dataset import ASCADv2_MultiTask_Dataset_Fast
from model import ASCADv2_MultiTask_Whole_Model
from utils.evaluator import verify_global_rank

# ============================================================================
# Logging Helper
# ============================================================================
def log_to_file(filename, epoch, content_dict):
    with open(filename, 'a') as f:
        f.write(f"Epoch {epoch}:\n")
        for k, v in content_dict.items():
            f.write(f"  {k}: {v}\n")
        f.write("-" * 50 + "\n")

# ============================================================================
# Main Loop
# ============================================================================
def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("true", "1", "yes", "y", "t"):
        return True
    if v in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected for slot_order.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Exp2/3 (CNN+MLP multitask)")
    parser.add_argument(
        "--num_traces",
        type=int,
        default=200000,
        choices=[200000, 100000, 60000],
        help="Number of training traces to use."
    )
    parser.add_argument(
        "--slot_order",
        type=str2bool,
        default=True,
        help="Use slot-order labels (True, Exp2) or byte-order labels (False, Exp3)."
    )
    args = parser.parse_args()

    # 
    H5_PATH = "data/Ascad_v2_dataset_extracted.h5"
    BATCH_SIZE = 1024
    EPOCHS = 25
    LR = 3e-4
    slot_order = args.slot_order
    num_traces = args.num_traces
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SAVE_DIR = f"./checkpoints_repro_global_rank_slotorder_{slot_order}_traces_{num_traces}"
    LOG_TRAIN = os.path.join(SAVE_DIR, "train_log.txt")
    LOG_VERIFY = os.path.join(SAVE_DIR, "verify_log.txt")
    
    if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)
    #  Log 
    with open(LOG_TRAIN, 'w') as f: f.write("Epoch,Loss,BetaAcc,ByteAccs\n")
    with open(LOG_VERIFY, 'w') as f: f.write("Epoch,BetaAcc,BetaGlobalRank,BytesGlobalRankAvg,BytesGlobalRankDetail\n")
    
    # 1. Data Setup
    train_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='training', slot_order=slot_order)
    val_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='validation', slot_order=slot_order)

    if num_traces < len(train_dataset):
        train_dataset = Subset(train_dataset, np.arange(num_traces))
    elif num_traces > len(train_dataset):
        raise ValueError(f"num_traces={num_traces} exceeds training split size={len(train_dataset)}")

    real_trace_len = val_dataset.traces.shape[1]
    print(f"Detected trace length: {real_trace_len}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    #  2000 
    subset_indices = np.arange(2000)
    val_subset = Subset(val_dataset, subset_indices)
    val_loader_subset = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    # 2. Model & Opt
    model = ASCADv2_MultiTask_Whole_Model(trace_len=real_trace_len).to(DEVICE)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=LR)
    criterion = nn.NLLLoss()
    
    best_global_rank = 256.0 # 

    print("Start Training with Global Accumulated Error-Rank...")

    for epoch in range(EPOCHS):
        # === Training ===
        model.train()
        train_loss = 0
        correct_beta = 0
        correct_bytes = np.zeros(16)
        total_train = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        for traces, alphas, labels_all, labels_rin in loop:
            traces, alphas = traces.to(DEVICE), alphas.to(DEVICE)
            labels_all, labels_rin = labels_all.to(DEVICE), labels_rin.to(DEVICE)
            
            optimizer.zero_grad()
            outputs_list, prob_rin = model(traces, alphas)
            
            loss = 0
            for k in range(16):
                loss += criterion(torch.log(outputs_list[k] + 1e-12), labels_all[:, k])
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            total_train += labels_rin.size(0)
            
            # Simple Accuracy Stats
            with torch.no_grad():
                _, pred_beta = prob_rin.max(1)
                correct_beta += pred_beta.eq(labels_rin).sum().item()
                for k in range(16):
                    _, pred = outputs_list[k].max(1)
                    correct_bytes[k] += pred.eq(labels_all[:, k]).sum().item()
            
            loop.set_postfix(loss=train_loss/len(loop), beta=f"{(correct_beta/total_train)*100:.1f}%")
            
        # Log Train
        train_byte_str = " | ".join([f"{c/total_train:.2%}" for c in correct_bytes])
        with open(LOG_TRAIN, 'a') as f:
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Loss: {train_loss / len(train_loader):.4f}\n")
            f.write(f"  Beta Acc: {correct_beta/total_train:.2%}\n")
            f.write(f"  Bytes Acc: {train_byte_str}\n")
            f.write("-" * 50 + "\n")

        # === Verification (Global Accumulated Rank) ===
        print(f"Verifying Global Rank on {len(subset_indices)} traces...")
        
        #  evaluator 
        beta_acc, beta_global_rank, avg_byte_rank, bytes_global_ranks = verify_global_rank(model, val_loader_subset, DEVICE)
        
        # 
        print(f"--> [Verify] Beta Acc: {beta_acc:.2%}")
        print(f"--> [Verify] Beta Global Rank (2k traces): {beta_global_rank} (0 is best)")
        print(f"--> [Verify] Bytes Global Rank Avg: {avg_byte_rank:.2f}")
        print(f"    Details: {bytes_global_ranks}")
        
        # Log to file
        with open(LOG_VERIFY, 'a') as f:
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Beta Acc: {beta_acc:.2%}\n")
            f.write(f"  Beta Global Rank: {beta_global_rank}\n")
            f.write(f"  Bytes Global Rank Avg: {avg_byte_rank:.4f}\n")
            f.write(f"  Bytes Detail: {bytes_global_ranks}\n")
            f.write("-" * 50 + "\n")
        
        # Save Best
        if avg_byte_rank < best_global_rank:
            print(f" New Best Global Rank! ({best_global_rank:.2f} -> {avg_byte_rank:.2f}) Saving...")
            best_global_rank = avg_byte_rank
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model_best_rank.pth"))
        
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model_latest.pth"))
