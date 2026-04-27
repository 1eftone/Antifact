import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import h5py
from tqdm import tqdm
import datetime
from utils.dataset import ASCADv2AugmentedDataset

# =================   =================
def write_log(filename, content):
    with open(filename, 'a', encoding='utf-8') as f:
        f.write(content + '\n')

# =================   () =================
def verify_multihead(model, file_path):
    LOG_FILE = "val_rank_report.log"
    header = f"\n{'='*50}\n   PMA  (Epoch Check) {datetime.datetime.now().strftime('%H:%M:%S')}\n{'='*50}"
    print(header)
    write_log(LOG_FILE, header)
    
    limit = 2000
    dataset = ASCADv2AugmentedDataset(file_path, 'Attack_traces', max_samples=limit, augment=False)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    with h5py.File(file_path, 'r') as f:
        true_labels_all = f['Attack_traces']['labels']['sbox_masked_with_perm'][:limit]
    
    model.eval()
    accumulators = np.zeros((16, 256))
    total_processed = 0
    val_correct_sum = 0
    val_total_samples = 0
    
    with torch.no_grad():
        for traces, _ in tqdm(loader, desc="Verifying"):
            traces = traces.to(DEVICE)
            logits = model(traces)
            log_probs = F.log_softmax(logits, dim=2).cpu().numpy()
            curr_bs = len(traces)
            batch_labels = true_labels_all[total_processed : total_processed + curr_bs]
            
            for b_idx in range(16):
                for k in range(256):
                    target_classes = batch_labels[:, b_idx] ^ k
                    rows = np.arange(curr_bs)
                    accumulators[b_idx, k] += np.sum(log_probs[:, b_idx, :][rows, target_classes])
            
            _, preds = logits.max(dim=2)
            val_correct_sum += (preds.cpu().numpy() == batch_labels).sum()
            val_total_samples += batch_labels.size
            total_processed += curr_bs

    val_acc = (val_correct_sum / val_total_samples) * 100.0
    acc_msg = f"Validation Accuracy (Global): {val_acc:.2f}%"
    print(acc_msg)
    write_log(LOG_FILE, acc_msg)
    
    success_count = 0
    ranks = []
    for b_idx in range(16):
        sorted_keys = np.argsort(accumulators[b_idx])[::-1]
        rank_of_zero = np.where(sorted_keys == 0)[0][0]
        ranks.append(rank_of_zero)
        if rank_of_zero == 0: success_count += 1
        
        msg = f"Byte {b_idx:02d}: Rank {rank_of_zero:>3} | Top1 Key: {sorted_keys[0]:>3} {'' if rank_of_zero==0 else ''}"
        print(msg)
        write_log(LOG_FILE, msg)
        
    avg_rank = np.mean(ranks)
    footer = f"\nTotal Success: {success_count}/16 | Avg Rank: {avg_rank:.2f}\n{'-'*50}"
    print(footer)
    write_log(LOG_FILE, footer)
    
    #  Rank  Accuracy Tie-breaking
    return avg_rank, val_acc



# Task 2
def verify_global_rank(model, val_loader, device):
    """
     Global Accumulated Rank 
    """
    model.eval()
    val_correct_beta = 0
    total_val = 0
    
    #  0-255  tensor gather 
    RANGE_256 = torch.arange(256, device=device).unsqueeze(0) # shape: [1, 256]

    #  (Log Probability Accumulator)
    #  [16, 256], index 0 
    global_acc_log_probs = torch.zeros(16, 256, device=device)
    
    # Beta 
    beta_acc_log_probs = torch.zeros(256, device=device)

    # print(f"Verifying Global Rank...")
    
    with torch.no_grad():
        for traces, alphas, labels_all, labels_rin in val_loader:
            traces, alphas = traces.to(device), alphas.to(device)
            labels_all, labels_rin = labels_all.to(device), labels_rin.to(device)
            
            # outputs_list: 16 [Batch, 256] 
            # prob_rin: [Batch, 256] 
            outputs_list, prob_rin = model(traces, alphas)
            
            total_val += labels_rin.size(0)

            # --- 1.  Beta (Rin) ---
            # Acc
            _, pred_beta = prob_rin.max(1)
            val_correct_beta += pred_beta.eq(labels_rin).sum().item()
            
            # Rank Accumulation Trick:
            #  label  index 0
            # Gather index = label ^ [0, 1, ..., 255]
            log_prob_rin = torch.log(prob_rin + 1e-12)
            beta_gather_idx = RANGE_256 ^ labels_rin.unsqueeze(1) # Broadcast XOR
            # align_log_prob[i, 0]  log_prob[i, label[i]] ()
            aligned_beta_log = torch.gather(log_prob_rin, 1, beta_gather_idx)
            # 
            beta_acc_log_probs += aligned_beta_log.sum(dim=0)

            # --- 2.  16 Bytes ---
            for k in range(16):
                log_probs = torch.log(outputs_list[k] + 1e-12)
                labels_k = labels_all[:, k]
                
                # : indices[i, x] = labels_k[i] ^ x
                #  gather ,  index 0  index (0 ^ label) = label
                gather_idx = RANGE_256 ^ labels_k.unsqueeze(1)
                
                aligned_log_probs = torch.gather(log_probs, 1, gather_idx)
                
                # 
                global_acc_log_probs[k] += aligned_log_probs.sum(dim=0)
    
    # ===  Global Rank ===
    # 1. Beta Rank
    #  index 0 ( Correct Error = 0) 
    # argsort descending=True 
    sorted_vals, sorted_indices = torch.sort(beta_acc_log_probs, descending=True)
    #  index 0 
    beta_global_rank = (sorted_indices == 0).nonzero(as_tuple=True)[0].item()

    # 2. Bytes Rank
    bytes_global_ranks = []
    for k in range(16):
        sorted_vals, sorted_indices = torch.sort(global_acc_log_probs[k], descending=True)
        rank = (sorted_indices == 0).nonzero(as_tuple=True)[0].item()
        bytes_global_ranks.append(rank)
    
    avg_byte_rank = np.mean(bytes_global_ranks)

    beta_acc = val_correct_beta / total_val
    
    return beta_acc, beta_global_rank, avg_byte_rank, bytes_global_ranks



