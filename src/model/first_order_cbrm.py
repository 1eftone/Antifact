import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
import os
import time

# ============================================================================
# 1.  (GF256)
# ============================================================================
LOG_TABLE = [0, 0, 25, 1, 50, 2, 26, 198, 75, 199, 27, 104, 51, 238, 223, 3, 100, 4, 224, 14, 52, 141, 129, 239, 76, 113, 8, 200, 248, 105, 28, 193, 125, 194, 29, 181, 249, 185, 39, 106, 77, 228, 166, 114, 154, 201, 9, 120, 101, 47, 138, 5, 33, 15, 225, 36, 18, 240, 130, 69, 53, 147, 218, 142, 150, 143, 219, 189, 54, 208, 206, 148, 19, 92, 210, 241, 64, 70, 131, 56, 102, 221, 253, 48, 191, 6, 139, 98, 179, 37, 226, 152, 34, 136, 145, 16, 126, 110, 72, 195, 163, 182, 30, 66, 58, 107, 40, 84, 250, 133, 61, 186, 43, 121, 10, 21, 155, 159, 94, 202, 78, 212, 172, 229, 243, 115, 167, 87, 175, 88, 168, 80, 244, 234, 214, 116, 79, 174, 233, 213, 231, 230, 173, 232, 44, 215, 117, 122, 235, 22, 11, 245, 89, 203, 95, 176, 156, 169, 81, 160, 127, 12, 246, 111, 23, 196, 73, 236, 216, 67, 31, 45, 164, 118, 123, 183, 204, 187, 62, 90, 251, 96, 177, 134, 59, 82, 161, 108, 170, 85, 41, 157, 151, 178, 135, 144, 97, 190, 220, 252, 188, 149, 207, 205, 55, 63, 91, 209, 83, 57, 132, 60, 65, 162, 109, 71, 20, 42, 158, 93, 86, 242, 211, 171, 68, 17, 146, 217, 35, 32, 46, 137, 180, 124, 184, 38, 119, 153, 227, 165, 103, 74, 237, 222, 197, 49, 254, 24, 13, 99, 140, 128, 192, 247, 112, 7]
ALOG_TABLE = [1, 3, 5, 15, 17, 51, 85, 255, 26, 46, 114, 150, 161, 248, 19, 53, 95, 225, 56, 72, 216, 115, 149, 164, 247, 2, 6, 10, 30, 34, 102, 170, 229, 52, 92, 228, 55, 89, 235, 38, 106, 190, 217, 112, 144, 171, 230, 49, 83, 245, 4, 12, 20, 60, 68, 204, 79, 209, 104, 184, 211, 110, 178, 205, 76, 212, 103, 169, 224, 59, 77, 215, 98, 166, 241, 8, 24, 40, 120, 136, 131, 158, 185, 208, 107, 189, 220, 127, 129, 152, 179, 206, 73, 219, 118, 154, 181, 196, 87, 249, 16, 48, 80, 240, 11, 29, 39, 105, 187, 214, 97, 163, 254, 25, 43, 125, 135, 146, 173, 236, 47, 113, 147, 174, 233, 32, 96, 160, 251, 22, 58, 78, 210, 109, 183, 194, 93, 231, 50, 86, 250, 21, 63, 65, 195, 94, 226, 61, 71, 201, 64, 192, 91, 237, 44, 116, 156, 191, 218, 117, 159, 186, 213, 100, 172, 239, 42, 126, 130, 157, 188, 223, 122, 142, 137, 128, 155, 182, 193, 88, 232, 35, 101, 175, 234, 37, 111, 177, 200, 67, 197, 84, 252, 31, 33, 99, 165, 244, 7, 9, 27, 45, 119, 153, 176, 203, 70, 202, 69, 207, 74, 222, 121, 139, 134, 145, 168, 227, 62, 66, 198, 81, 243, 14, 18, 54, 90, 238, 41, 123, 141, 140, 143, 138, 133, 148, 167, 242, 13, 23, 57, 75, 221, 124, 132, 151, 162, 253, 28, 36, 108, 180, 199, 82, 246, 1]

def multGF256(a, b):
    if (a == 0) or (b == 0): return 0
    else: return ALOG_TABLE[(LOG_TABLE[a] + LOG_TABLE[b]) % 255]

# ============================================================================
# 2. PyTorch Layers ( Fix)
# ============================================================================
class XorLayer(nn.Module):
    def __init__(self, classes=256):
        super(XorLayer, self).__init__()
        all_maps = np.zeros((classes, classes), dtype=np.int64)
        for i in range(classes):
            for j in range(classes):
                all_maps[i, i ^ j] = j
        self.register_buffer('mapping_indices', torch.from_numpy(all_maps))

    def forward(self, logits_intermediate, probs_rin):
        # Branch 2  Logits Softmax 
        probs_intermediate = F.softmax(logits_intermediate, dim=1) 
        p2 = probs_rin[:, self.mapping_indices]
        res = torch.einsum('bj,bjk->bk', probs_intermediate, p2)
        return res

class MultiLayer(nn.Module):
    def __init__(self, classes=256):
        super(MultiLayer, self).__init__()
        #  (Gather Table)
        # Table[alpha][decoded_val] = encoded_val
        #  decoded_val
        #  encoded_val = decoded_val * alpha
        
        gather_table = np.zeros((classes, classes), dtype=np.int64)
        for alpha in range(classes):
            for decoded_val in range(classes):
                # 
                encoded_val = multGF256(decoded_val, alpha) 
                gather_table[alpha, decoded_val] = encoded_val
        
        #  buffer
        self.register_buffer('gather_table', torch.from_numpy(gather_table))

    def forward(self, xor_output_probs, alpha_labels):
        """Apply alpha-dependent GF(256) probability remapping."""
        
        # 1.  alpha One-hot Index
        # DataLoader  One-hot Dataset  Index 
        #  argmax 
        if alpha_labels.dim() == 2: 
            alpha_indices = alpha_labels.argmax(dim=1)
        else:
            alpha_indices = alpha_labels

        # 2.  Batch 
        # self.gather_table shape: [256, 256]
        # batch_indices shape: [Batch, 256]
        #  trace 
        batch_indices = self.gather_table[alpha_indices] 

        # 3.  Gather  ()
        # xor_output_probs.gather(1, batch_indices) 
        #  b  i  b  batch_indices[b, i] 
        final_probs = xor_output_probs.gather(1, batch_indices)
        
        return final_probs
    


# ============================================================================
# 3. Model Components (Xavier Init)
# ============================================================================
def init_weights(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class CNNCore(nn.Module):
    def __init__(self, convolution_blocks, kernel_sizes, filters, strides, pooling_size):
        super(CNNCore, self).__init__()
        self.blocks = nn.ModuleList()
        in_channels = 1
        for i in range(convolution_blocks):
            k_size = kernel_sizes[i] if i < len(kernel_sizes) else kernel_sizes[-1]
            padding = (k_size - 1) // 2
            self.blocks.append(nn.Sequential(
                nn.Conv1d(in_channels, filters, kernel_size=k_size, stride=strides, padding=padding),
                nn.BatchNorm1d(filters),
                nn.SELU(),
                nn.AvgPool1d(kernel_size=pooling_size, stride=pooling_size)
            ))
            in_channels = filters
        self.flatten = nn.Flatten()
        self.apply(init_weights)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.flatten(x)
        return x

class DenseCore(nn.Module):
    def __init__(self, input_dim, dense_blocks, dense_units, activated=False):
        super(DenseCore, self).__init__()
        self.blocks = nn.ModuleList()
        current_dim = input_dim
        for _ in range(dense_blocks):
            self.blocks.append(nn.Sequential(
                nn.Linear(current_dim, dense_units),
                nn.SELU(),
                nn.BatchNorm1d(dense_units)
            ))
            current_dim = dense_units
        self.activated = activated
        self.final_layer = nn.Linear(current_dim, 256)
        self.apply(init_weights)
        
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.final_layer(x)
        if self.activated:
            x = F.softmax(x, dim=1)
        return x

# ============================================================================
# 4. Whole Model
# ============================================================================
class ASCADv2_MultiTask_Whole_Model(nn.Module):
    def __init__(self, trace_len):
        super(ASCADv2_MultiTask_Whole_Model, self).__init__()
        self.conv_blocks = 2
        self.filters = 16
        self.kernel_sizes = [11, 11]
        self.dense_blocks = 2
        self.dense_units = 256
        self.pooling_size = 2
        
        # Branch 1: Rin (Mask) -> Softmax
        self.cnn_rin = CNNCore(convolution_blocks=1, kernel_sizes=[32], filters=16, strides=5, pooling_size=2)
        with torch.no_grad():
            dummy = torch.zeros(1, trace_len, 1)
            rin_dim = self.cnn_rin(dummy).shape[1]
        self.dense_rin = DenseCore(rin_dim, dense_blocks=2, dense_units=256, activated=True)
        
        # Branch 2: Trunk -> Heads (Linear)
        self.cnn_inter_trunk = CNNCore(self.conv_blocks, self.kernel_sizes, self.filters, 1, self.pooling_size)
        with torch.no_grad():
            trunk_dim = self.cnn_inter_trunk(dummy).shape[1]
            
        self.heads = nn.ModuleList([
            DenseCore(trunk_dim, self.dense_blocks, self.dense_units, activated=False)
            for _ in range(16)
        ])
        
        self.xor_layer = XorLayer()
        self.multi_layer = MultiLayer()

    def forward(self, traces, alpha):
        rin_feat = self.cnn_rin(traces)
        prob_rin = self.dense_rin(rin_feat)
        
        trunk_feat = self.cnn_inter_trunk(traces)
        outputs = []
        for byte_idx in range(16):
            logits_inter = self.heads[byte_idx](trunk_feat)
            xor_out_probs = self.xor_layer(logits_inter, prob_rin) # Inside: softmax(logits) * prob_rin
            final_out_probs = self.multi_layer(xor_out_probs, alpha)
            outputs.append(final_out_probs)
            
        return outputs, prob_rin

# ============================================================================
# 5. Dataset (Fast RAM, No Norm)
# ============================================================================
class ASCADv2_MultiTask_Dataset_Fast(Dataset):
    def __init__(self, h5_path, partition='training'):
        print(f"[{partition}] Loading data into RAM...")
        with h5py.File(h5_path, 'r') as f:
            group = f[partition]
            # No Normalization
            self.traces = group['traces'][:, 4088:].astype(np.float32)
            self.traces = np.expand_dims(self.traces, axis=-1)
            
            self.alphas = group['labels']['alpha'][:]
            self.perms = group['labels']['p'][:]
            self.t1 = group['labels']['t1'][:]
            self.rin = group['labels']['rin'][:]
        self.n_traces = len(self.traces)

    def __len__(self):
        return self.n_traces

    def __getitem__(self, idx):
        trace = self.traces[idx]
        a_val = self.alphas[idx]
        a_onehot = np.zeros(256, dtype=np.float32)
        a_onehot[a_val] = 1.0
        p_vals = self.perms[idx]
        labels = self.t1[idx, p_vals]
        #labels = self.t1[idx]
        rin_label = self.rin[idx]
        return (torch.from_numpy(trace), torch.from_numpy(a_onehot),
                torch.tensor(labels, dtype=torch.long), torch.tensor(rin_label, dtype=torch.long))

# ============================================================================
# 6. Logging Helper
# ============================================================================
def log_to_file(filename, epoch, content_dict):
    with open(filename, 'a') as f:
        f.write(f"Epoch {epoch}:\n")
        for k, v in content_dict.items():
            f.write(f"  {k}: {v}\n")
        f.write("-" * 50 + "\n")

# 7. Main Loop (Modified for Global Accumulated Rank)
# ============================================================================
if __name__ == "__main__":
    # 
    H5_PATH = "data/Ascad_v2_dataset_extracted.h5"
    BATCH_SIZE = 1024
    EPOCHS = 25
    LR = 3e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SAVE_DIR = "./checkpoints_repro_global_rank_4088_with_permutation" # 
    LOG_TRAIN = os.path.join(SAVE_DIR, "train_log.txt")
    LOG_VERIFY = os.path.join(SAVE_DIR, "verify_log.txt")
    
    if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)
    #  Log 
    with open(LOG_TRAIN, 'w') as f: f.write("Epoch,Loss,BetaAcc,ByteAccs\n")
    with open(LOG_VERIFY, 'w') as f: f.write("Epoch,BetaAcc,BetaGlobalRank,BytesGlobalRankAvg,BytesGlobalRankDetail\n")
    
    # 1. Data Setup
    #  Dataset 
    train_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='training')
    val_dataset = ASCADv2_MultiTask_Dataset_Fast(H5_PATH, partition='validation')
    
    real_trace_len = train_dataset.traces.shape[1]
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

    #  0-255  tensor gather 
    RANGE_256 = torch.arange(256, device=DEVICE).unsqueeze(0) # shape: [1, 256]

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
        model.eval()
        val_correct_beta = 0
        total_val = 0
        
        #  (Log Probability Accumulator)
        #  [16, 256], index 0 
        global_acc_log_probs = torch.zeros(16, 256, device=DEVICE)
        
        # Beta 
        beta_acc_log_probs = torch.zeros(256, device=DEVICE)

        print(f"Verifying Global Rank on {len(subset_indices)} traces...")
        
        with torch.no_grad():
            for traces, alphas, labels_all, labels_rin in val_loader_subset:
                traces, alphas = traces.to(DEVICE), alphas.to(DEVICE)
                labels_all, labels_rin = labels_all.to(DEVICE), labels_rin.to(DEVICE)
                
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
        
        # 
        print(f"--> [Verify] Beta Acc: {val_correct_beta/total_val:.2%}")
        print(f"--> [Verify] Beta Global Rank (2k traces): {beta_global_rank} (0 is best)")
        print(f"--> [Verify] Bytes Global Rank Avg: {avg_byte_rank:.2f}")
        print(f"    Details: {bytes_global_ranks}")
        
        # Log to file
        with open(LOG_VERIFY, 'a') as f:
            f.write(f"Epoch {epoch+1}:\n")
            f.write(f"  Beta Acc: {val_correct_beta/total_val:.2%}\n")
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
