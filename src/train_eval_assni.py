import os
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import csv

from dataset import ASCADv2MultiTaskDataset, setup_seed, seed_worker
from model import (MultiResNetSCA_1, MultiResNetSCA_2,
                   MultiSetTransformerSCA_3, MultiSetTransformerSCA_4,
                   MultiSetTransformerSCA_5, MultiSetTransformerSCA_6,
                   MultiSetTransformerSCA_7, MultiSetTransformerSCA_8,
                   MultiSetTransformerSCA_9)

def write_log(filename, content):
    with open(filename, 'a', encoding='utf-8') as f:
        f.write(content + '\n')

def get_args():
    parser = argparse.ArgumentParser(description="MultiResNetSCA Training and Attack")
    parser.add_argument('--model_type', type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9], default=1,
                        help='1:34b, 2:18b, 3:Trans, 4:Trans+PE, 5:DirectPMA, 6:DirectPMA+PE, '
                             '7:34b-DirectPMA, 8:34b-DirectPMA+PE, 9:E2E-SchemeAware')
    parser.add_argument('--augment', action='store_true', help='Enable data augmentation (random shift and noise) for training dataset')
    parser.add_argument('--epochs', type=int, default=15, help='Max epochs (15 for M1, 18 for M2)')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate (default: 1e-3)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--dataset', type=str, required=True, help='Path to ascadv2-extracted.h5')
    parser.add_argument('--mode', type=str, choices=['train', 'attack'], default='train', help='Train or evaluate attack')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth', help='Path to load/save model')
    parser.add_argument('--ge_traces', type=int, default=2000, help='Number of traces for per-epoch GE evaluation (default: 2000)')
    parser.add_argument('--no_aux_loss', action='store_true', help='Disable auxiliary loss for alpha/beta in Model-9')
    return parser.parse_args()

# ==============================================================================
# Helper: Build model by type
# ==============================================================================
def build_model(model_type, device):
    if model_type == 1:
        model = MultiResNetSCA_1().to(device)
        name = "MultiResNetSCA-1 (34 branches)"
    elif model_type == 2:
        model = MultiResNetSCA_2().to(device)
        name = "MultiResNetSCA-2 (18 branches)"
    elif model_type == 3:
        model = MultiSetTransformerSCA_3().to(device)
        name = "MultiSetTransformerSCA-3 (SAB, No PE)"
    elif model_type == 4:
        model = MultiSetTransformerSCA_4().to(device)
        name = "MultiSetTransformerSCA-4 (SAB + PE)"
    elif model_type == 5:
        model = MultiSetTransformerSCA_5().to(device)
        name = "MultiSetTransformerSCA-5 (No SAB, No PE, Direct PMA)"
    elif model_type == 6:
        model = MultiSetTransformerSCA_6().to(device)
        name = "MultiSetTransformerSCA-6 (No SAB + PE, Direct PMA)"
    elif model_type == 7:
        model = MultiSetTransformerSCA_7().to(device)
        name = "MultiSetTransformerSCA-7 (34 branches, No SAB, No PE)"
    elif model_type == 8:
        model = MultiSetTransformerSCA_8().to(device)
        name = "MultiSetTransformerSCA-8 (34 branches, No SAB + PE)"
    else:  # 9
        model = MultiSetTransformerSCA_9().to(device)
        name = "MultiSetTransformerSCA-9 (E2E Scheme-Aware FiLM+XORConv)"
    return model, name

# ==============================================================================
# Train
# ==============================================================================
def train(args):
    setup_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Init Dataset (ascadv2-extracted.h5)
    train_dataset = ASCADv2MultiTaskDataset(args.dataset, group_name='Profiling_traces', max_samples=400000, augment=args.augment)
    val_dataset = ASCADv2MultiTaskDataset(args.dataset, group_name='Attack_traces', augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=4, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, worker_init_fn=seed_worker)
    
    # Init Model
    model, model_name = build_model(args.model_type, device)
    print(f"{model_name} initialized.")
        
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
        
    # Optimizer: Adam for CNNs (1,2), AdamW for Transformers (3-9)
    if args.model_type in [1, 2]:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        transformer_lr = 3e-4 if args.lr == 1e-3 else args.lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=transformer_lr, weight_decay=1e-4)
        print(f"Using AdamW optimizer with lr={transformer_lr} for Set Transformer.")
        
    criterion = nn.CrossEntropyLoss()
    nll_criterion = nn.NLLLoss()  # For Model-9 (log-prob output)
    
    log_file = f"train_model{args.model_type}_epoch.log"
    with open(log_file, 'w') as f:
        f.write("Epoch,TrainLoss,ValLoss,AvgRank,AccAlpha,AccBeta,ByteAcc,ByteRanks\n")
        
    best_val_ce = float('inf')
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        
        # Dataset returns: (trace, alpha, beta, sbox_m, sbox_mp, perm, sbox_um)
        for batch_idx, (traces, alpha, beta, sbox_m, sbox_mp, perm, sbox_um) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} Train")):
            traces = traces.to(device)
            alpha = alpha.to(device)
            beta = beta.to(device)
            sbox_m = sbox_m.to(device)
            sbox_mp = sbox_mp.to(device)
            perm = perm.to(device)
            sbox_um = sbox_um.to(device)
            
            optimizer.zero_grad()
            
            if args.model_type == 9:
                # Model-9: End-to-End Scheme-Aware
                alpha_logits, beta_logits, sbox_log_probs = model(traces)
                
                # Main loss: NLL on unmasked SBox output
                loss_sbox = 0
                for i in range(16):
                    loss_sbox += nll_criterion(sbox_log_probs[i], sbox_um[:, i])
                
                loss = loss_sbox
                
                if not args.no_aux_loss:
                    # Provide exact physical meaning via Aux Loss (Bypasses any degenerate solutions)
                    loss_alpha = criterion(alpha_logits, alpha)
                    loss_beta = criterion(beta_logits, beta)
                    loss += loss_alpha + loss_beta
                else:
                    # Pure E2E Mode: Defend against Mode Collapse (Degenerate Shortcut)
                    # The theoretical critic points out the model could just output constant alpha=1, beta=0.
                    # We forcefully plug this by mandating that the batch-marginal distribution must have high entropy
                    # (since true alpha and beta are uniformly distributed across the dataset).
                    p_alpha_batch_avg = F.softmax(alpha_logits, dim=1).mean(dim=0)
                    p_beta_batch_avg = F.softmax(beta_logits, dim=1).mean(dim=0)
                    
                    entropy_alpha = -torch.sum(p_alpha_batch_avg * torch.log(p_alpha_batch_avg + 1e-12))
                    entropy_beta  = -torch.sum(p_beta_batch_avg * torch.log(p_beta_batch_avg + 1e-12))
                    
                    # MAXIMIZE entropy -> Minimize (log(256) - entropy). We scale it lightly (0.5) to act as a gentle physical prior.
                    loss_reg = (5.545 - entropy_alpha) + (5.545 - entropy_beta)
                    loss += 0.5 * loss_reg
            else:
                outputs = model(traces)
                loss = 0
                if args.model_type in [1, 7, 8]:
                    loss += criterion(outputs[0], alpha)
                    loss += criterion(outputs[1], beta)
                    for i in range(16):
                        loss += criterion(outputs[i+2], sbox_m[:, i])
                    for i in range(16):
                        loss += criterion(outputs[i+18], perm[:, i])
                else:
                    loss += criterion(outputs[0], alpha)
                    loss += criterion(outputs[1], beta)
                    for i in range(16):
                        loss += criterion(outputs[i+2], sbox_mp[:, i])
                    
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # ======================================================================
        # Validation + GE Evaluation
        # ======================================================================
        model.eval()
        val_loss = 0.0
        accumulators = np.zeros((16, 256))
        ge_trace_count = 0
        
        total_val_samples = 0
        correct_alpha = 0
        correct_beta = 0
        correct_bytes = np.zeros(16)
        
        with torch.no_grad():
            for traces, alpha, beta, sbox_m, sbox_mp, perm, sbox_um in tqdm(val_loader, desc=f"Epoch {epoch+1} Val"):
                traces = traces.to(device)
                alpha = alpha.to(device)
                beta = beta.to(device)
                sbox_m = sbox_m.to(device)
                sbox_mp = sbox_mp.to(device)
                perm = perm.to(device)
                sbox_um = sbox_um.to(device)
                
                total_val_samples += traces.size(0)
                
                if args.model_type == 9:
                    # ---- Model-9 Validation ----
                    alpha_logits, beta_logits, sbox_log_probs = model(traces)
                    
                    # Accuracies
                    pred_alpha = alpha_logits.argmax(dim=1)
                    pred_beta = beta_logits.argmax(dim=1)
                    correct_alpha += pred_alpha.eq(alpha).sum().item()
                    correct_beta += pred_beta.eq(beta).sum().item()
                    
                    for i in range(16):
                        pred_byte = sbox_log_probs[i].argmax(dim=1)
                        correct_bytes[i] += pred_byte.eq(sbox_um[:, i]).sum().item()
                    
                    # Loss
                    loss_a = criterion(alpha_logits, alpha)
                    loss_b = criterion(beta_logits, beta)
                    loss_s = sum(nll_criterion(sbox_log_probs[i], sbox_um[:, i]) for i in range(16))
                    
                    val_loss += loss_s.item()
                    if not args.no_aux_loss:
                        val_loss += (loss_a + loss_b).item()
                    
                    # GE accumulation (on unmasked SBox output)
                    if ge_trace_count < args.ge_traces:
                        batch_labels = sbox_um.cpu().numpy()
                        curr_bs = traces.shape[0]
                        n_use = min(curr_bs, args.ge_traces - ge_trace_count)
                        for b_idx in range(16):
                            log_probs_b = sbox_log_probs[b_idx].cpu().numpy()
                            for k in range(256):
                                target_classes = batch_labels[:n_use, b_idx] ^ k
                                rows = np.arange(n_use)
                                accumulators[b_idx, k] += np.sum(log_probs_b[rows, target_classes])
                        ge_trace_count += n_use
                    
                else:
                    # ---- Models 1-8 Validation ----
                    outputs = model(traces)
                    
                    pred_alpha = outputs[0].argmax(dim=1)
                    pred_beta = outputs[1].argmax(dim=1)
                    correct_alpha += pred_alpha.eq(alpha).sum().item()
                    correct_beta += pred_beta.eq(beta).sum().item()
                    
                    for i in range(16):
                        pred_byte = outputs[i+2].argmax(dim=1)
                        if args.model_type in [1, 7, 8]:
                            correct_bytes[i] += pred_byte.eq(sbox_m[:, i]).sum().item()
                        else:
                            correct_bytes[i] += pred_byte.eq(sbox_mp[:, i]).sum().item()
                    
                    loss = 0
                    if args.model_type == 1:
                        loss += criterion(outputs[0], alpha)
                        loss += criterion(outputs[1], beta)
                        for i in range(16):
                            loss += criterion(outputs[i+2], sbox_m[:, i])
                        for i in range(16):
                            loss += criterion(outputs[i+18], perm[:, i])
                    else:
                        loss += criterion(outputs[0], alpha)
                        loss += criterion(outputs[1], beta)
                        for i in range(16):
                            loss += criterion(outputs[i+2], sbox_mp[:, i])
                    val_loss += loss.item()
                    
                    # GE accumulation
                    if ge_trace_count < args.ge_traces:
                        if args.model_type in [1, 7, 8]:
                            batch_labels = sbox_m.cpu().numpy()
                        else:
                            batch_labels = sbox_mp.cpu().numpy()
                            
                        curr_bs = traces.shape[0]
                        n_use = min(curr_bs, args.ge_traces - ge_trace_count)
                        for b_idx in range(16):
                            logits_b = outputs[b_idx + 2]
                            log_probs_b = F.log_softmax(logits_b, dim=1).cpu().numpy()
                            for k in range(256):
                                target_classes = batch_labels[:n_use, b_idx] ^ k
                                rows = np.arange(n_use)
                                accumulators[b_idx, k] += np.sum(log_probs_b[rows, target_classes])
                        ge_trace_count += n_use
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Compute ranks from accumulators
        ranks = []
        for b_idx in range(16):
            sorted_keys = np.argsort(accumulators[b_idx])[::-1]
            rank_of_zero = int(np.where(sorted_keys == 0)[0][0])
            ranks.append(rank_of_zero)
        avg_rank = np.mean(ranks)
        
        byte_ranks_str = " ".join([f"{r:3d}" for r in ranks])
        
        acc_alpha = 100. * correct_alpha / total_val_samples
        acc_beta = 100. * correct_beta / total_val_samples
        acc_bytes = 100. * correct_bytes / total_val_samples
        byte_acc_str = " ".join([f"{a:5.2f}" for a in acc_bytes])
        
        log_msg = (f"Epoch {epoch+1:02d} | TrainLoss: {avg_train_loss:.5f} | "
                   f"ValLoss: {avg_val_loss:.5f} | AvgRank: {avg_rank:.1f}\n"
                   f"  Acc: alpha={acc_alpha:.2f}% beta={acc_beta:.2f}%\n"
                   f"  ByteAcc: [{byte_acc_str}]\n"
                   f"  ByteRanks: [{byte_ranks_str}]")
        print(log_msg)
        
        ranks_csv = "[" + ",".join([str(r) for r in ranks]) + "]"
        byte_acc_csv = "[" + ",".join([f"{a:.2f}" for a in acc_bytes]) + "]"
        write_log(log_file, f"{epoch+1},{avg_train_loss:.5f},{avg_val_loss:.5f},{avg_rank:.1f},{acc_alpha:.2f},{acc_beta:.2f},\"{byte_acc_csv}\",\"{ranks_csv}\"")
        
        if avg_val_loss < best_val_ce:
            best_val_ce = avg_val_loss
            torch.save(model.state_dict(), args.checkpoint)
            print(f"[*] New best model saved to {args.checkpoint}")

# ==============================================================================
# Attack (GE Evaluation)
# ==============================================================================
def attack(args):
    setup_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Attack_traces as the test pool
    test_dataset = ASCADv2MultiTaskDataset(args.dataset, group_name='Attack_traces')
    test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False, num_workers=4)
    
    model, model_name = build_model(args.model_type, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    print(f"{model_name} loaded from {args.checkpoint}")
    
    n_samples = len(test_dataset)
    all_log_probs = []  # (N, 16, 256)
    true_labels = []    # (N, 16)
    
    print("Collecting predictions for Attack phase...")
    with torch.no_grad():
        for traces, alpha, beta, sbox_m, sbox_mp, perm, sbox_um in tqdm(test_loader):
            traces = traces.to(device)
            
            if args.model_type == 9:
                # Model-9: output is already log-probs of unmasked SBox
                alpha_logits, beta_logits, sbox_log_probs = model(traces)
                batch_log_probs = [lp.cpu().numpy() for lp in sbox_log_probs]
                batch_log_probs = np.stack(batch_log_probs, axis=1)  # (B, 16, 256)
                all_log_probs.append(batch_log_probs)
                true_labels.append(sbox_um.numpy())
            else:
                outputs = model(traces)
                batch_log_probs = []
                for i in range(16):
                    lps = F.log_softmax(outputs[i+2], dim=1).cpu().numpy()
                    batch_log_probs.append(lps)
                batch_log_probs = np.stack(batch_log_probs, axis=1)
                all_log_probs.append(batch_log_probs)
                
                if args.model_type in [1, 7, 8]:
                    true_labels.append(sbox_m.numpy())
                else:
                    true_labels.append(sbox_mp.numpy())
            
    all_log_probs = np.concatenate(all_log_probs, axis=0)  # (N, 16, 256)
    true_labels = np.concatenate(true_labels, axis=0)      # (N, 16)
    
    # =========================================================================
    # Paper-aligned GE evaluation
    # =========================================================================
    N_EXPERIMENTS = 500
    MAX_NA = min(1000, n_samples)
    trace_steps = np.arange(1, MAX_NA + 1)
    
    record_steps = list(range(1, 11)) + list(range(15, 101, 5)) + list(range(110, MAX_NA + 1, 10))
    record_steps = sorted(set([s for s in record_steps if s <= MAX_NA]))
    
    rank_history = np.zeros((len(record_steps), 16), dtype=float)
    
    print(f"Computing GE with {N_EXPERIMENTS} random experiments, N_a from 1 to {MAX_NA}...")
    
    for exp in tqdm(range(N_EXPERIMENTS), desc="Experiments"):
        perm_idx = np.random.permutation(n_samples)
        accumulators = np.zeros((16, 256))
        record_ptr = 0
        
        for na in range(1, MAX_NA + 1):
            idx = perm_idx[na - 1]
            for b_idx in range(16):
                lp = all_log_probs[idx, b_idx, :]
                lab = true_labels[idx, b_idx]
                for k in range(256):
                    accumulators[b_idx, k] += lp[lab ^ k]
            
            if record_ptr < len(record_steps) and na == record_steps[record_ptr]:
                for b_idx in range(16):
                    sorted_k = np.argsort(accumulators[b_idx])[::-1]
                    rank_of_zero = int(np.where(sorted_k == 0)[0][0])
                    rank_history[record_ptr, b_idx] += rank_of_zero
                record_ptr += 1
    
    rank_history /= N_EXPERIMENTS
    
    out_csv = f"ge_evolution_m{args.model_type}.csv"
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ["N_a"] + [f"Byte_{i}" for i in range(16)] + ["AvgRank"]
        writer.writerow(header)
        for i, na in enumerate(record_steps):
            avg_r = np.mean(rank_history[i])
            row = [na] + [f"{rank_history[i, b]:.2f}" for b in range(16)] + [f"{avg_r:.2f}"]
            writer.writerow(row)
    
    print(f"\n{'='*60}")
    print(f"GE Evolution Summary (averaged over {N_EXPERIMENTS} experiments)")
    print(f"{'='*60}")
    for i, na in enumerate(record_steps):
        avg_r = np.mean(rank_history[i])
        if na <= 10 or na % 50 == 0 or avg_r < 1.0:
            print(f"  N_a={na:4d} | AvgRank: {avg_r:6.2f}")
    
    for i, na in enumerate(record_steps):
        avg_r = np.mean(rank_history[i])
        if avg_r < 1.0:
            print(f"\n Average GE converges to <1 at N_a = {na} traces")
            break
    else:
        print(f"\n Average GE did not converge to <1 within {MAX_NA} traces.")
        
    print(f"GE Evolution saved to {out_csv}")

if __name__ == "__main__":
    args = get_args()
    if args.mode == 'train':
        train(args)
    else:
        attack(args)
