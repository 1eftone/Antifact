import argparse
import random
import os
import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.append('../')

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# 
from utils.dataset import ASCADv2_MultiTask_Dataset_Fast
from model import ASCADv2_Hybrid_Model_Slot
from utils.evaluator import verify_global_rank

# ============================================================================
# Helpers
# ============================================================================
def setup_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[Info] Random Seed set to: {seed}")

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("true", "1", "yes", "y", "t"):
        return True
    if v in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

# ============================================================================
# Main Loop
# ============================================================================
if __name__ == "__main__":

    # 1. 
    parser = argparse.ArgumentParser(description='ASCADv2 Hybrid Model Training')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed for reproducibility')
    parser.add_argument(
        '--num_traces',
        type=int,
        default=200000,
        choices=[200000, 100000, 60000],
        help='Number of training traces to use.'
    )
    parser.add_argument(
        '--slot_order',
        type=str2bool,
        default=False,
        help='Use slot-order labels (True) or byte-order labels (False).'
    )
    parser.add_argument(
        '--pe',
        type=str2bool,
        default=False,
        help='Enable positional encoding in the slot model.'
    )
    args = parser.parse_args()

    SEED = args.seed
    setup_seed(SEED)
    
    # 2. 
    SUPERVISED_BETA = False  
    H5_PATH = "data/Ascad_v2_dataset_extracted.h5"
    BATCH_SIZE = 512
    EPOCHS = 25
    LR = 1e-4
    slot_order = args.slot_order
    num_traces = args.num_traces
    use_pe = args.pe
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    mode_str = "supervised" if SUPERVISED_BETA else "implicit"
    SAVE_DIR = f"./checkpoints_hybrid_slotoder_{slot_order}_pe_{use_pe}_{mode_str}_bs_{BATCH_SIZE}_seed_{SEED}_traces_{num_traces}_epochs_{EPOCHS}"
    LOG_TRAIN = os.path.join(SAVE_DIR, "train_log.txt")
    LOG_VERIFY = os.path.join(SAVE_DIR, "verify_log.txt")
    
    if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)
    
    with open(LOG_TRAIN, 'w') as f: f.write("Epoch,TotalLoss,BetaAcc,ByteAccs,LR\n")
    with open(LOG_VERIFY, 'w') as f: f.write("Epoch,BetaAcc,BetaGlobalRank,BytesGlobalRankAvg,BytesGlobalRankDetail\n")
    
    # 3. Data & Model
    train_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='training', slot_order=slot_order)
    val_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='validation', slot_order=slot_order)
    if num_traces < len(train_dataset):
        train_dataset = Subset(train_dataset, np.arange(num_traces))
    elif num_traces > len(train_dataset):
        raise ValueError(f"num_traces={num_traces} exceeds training split size={len(train_dataset)}")

    real_trace_len = val_dataset.traces.shape[1]
    
    g = torch.Generator()
    g.manual_seed(SEED)
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
        num_workers=10, pin_memory=True, worker_init_fn=seed_worker, generator=g
    )
    
    subset_indices = np.arange(2000)
    val_loader_subset = DataLoader(
        Subset(val_dataset, subset_indices), batch_size=BATCH_SIZE, 
        shuffle=False, num_workers=10, worker_init_fn=seed_worker, generator=g
    )
    
    model = ASCADv2_Hybrid_Model_Slot(input_length=real_trace_len, use_pe=use_pe).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.NLLLoss()
    
    # 4. Schedulers
    warmup_epochs = 5
    scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS - warmup_epochs, eta_min=3e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs]
    )

    best_global_rank = 256.0

    print(f"Start Training (Mode: {mode_str.upper()}, Hybrid Slot Architecture)...")

    for epoch in range(EPOCHS):
        # === Training ===
        model.train()
        train_loss = 0
        correct_beta = 0
        correct_bytes = np.zeros(16)
        total_train = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for traces, alphas, labels_all, labels_rin in loop:
            # traces, alphas = traces.to(DEVICE), alphas.to(DEVICE)
            # labels_all, labels_rin = labels_all.to(DEVICE), labels_rin.to(DEVICE)
            traces = traces.to(DEVICE, non_blocking=True)
            alphas = alphas.to(DEVICE, non_blocking=True)
            labels_all = labels_all.to(DEVICE, non_blocking=True)
            labels_rin = labels_rin.to(DEVICE, non_blocking=True)
            
            optimizer.zero_grad()
            
            outputs_list, prob_rin = model(traces, alphas)
            
            loss = 0
            for k in range(16):
                loss += criterion(torch.log(outputs_list[k] + 1e-12), labels_all[:, k])
            
            if SUPERVISED_BETA:
                loss += criterion(torch.log(prob_rin + 1e-12), labels_rin)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            total_train += labels_rin.size(0)
            
            with torch.no_grad():
                _, pred_beta = prob_rin.max(1)
                correct_beta += pred_beta.eq(labels_rin).sum().item()
                for k in range(16):
                    _, pred = outputs_list[k].max(1)
                    correct_bytes[k] += pred.eq(labels_all[:, k]).sum().item()
            
            loop.set_postfix(loss=train_loss/len(loop), beta=f"{(correct_beta/total_train)*100:.1f}%")
            
        train_byte_str = " | ".join([f"{c/total_train:.2%}" for c in correct_bytes])
        
        # Scheduler Step & Logging
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        with open(LOG_TRAIN, 'a') as f:
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Total Loss: {train_loss / len(train_loader):.4f}\n")
            f.write(f"  Beta Acc: {correct_beta/total_train:.2%}\n")
            f.write(f"  Bytes Acc: {train_byte_str}\n")
            f.write(f"  Current LR: {current_lr:.2e}\n")
            f.write("-" * 50 + "\n")

        # === Verification ===
        print(f"Verifying Global Rank on {len(subset_indices)} traces...")
        
        #  evaluator 
        beta_acc, beta_global_rank, avg_byte_rank, bytes_global_ranks = verify_global_rank(model, val_loader_subset, DEVICE)
        
        print(f"--> [Verify] Beta Acc: {beta_acc:.2%}")
        print(f"--> [Verify] Beta Global Rank: {beta_global_rank}")
        print(f"--> [Verify] Bytes Global Rank Avg: {avg_byte_rank:.2f}")
        print(f"    Details: {bytes_global_ranks}")
        
        with open(LOG_VERIFY, 'a') as f:
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Beta Acc: {beta_acc:.2%}\n")
            f.write(f"  Beta Global Rank: {beta_global_rank}\n")
            f.write(f"  Bytes Global Rank Avg: {avg_byte_rank:.4f}\n")
            f.write(f"  Bytes Detail: {bytes_global_ranks}\n")
            f.write("-" * 50 + "\n")
        
        if avg_byte_rank < best_global_rank:
            print(f" New Best Global Rank! ({best_global_rank:.2f} -> {avg_byte_rank:.2f})")
            best_global_rank = avg_byte_rank
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model_best_rank.pth"))
        
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model_last.pth"))
