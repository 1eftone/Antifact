import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
# ============================================================================
# 1. GF(256) arithmetic
# ============================================================================
LOG_TABLE = [0, 0, 25, 1, 50, 2, 26, 198, 75, 199, 27, 104, 51, 238, 223, 3, 100, 4, 224, 14, 52, 141, 129, 239, 76, 113, 8, 200, 248, 105, 28, 193, 125, 194, 29, 181, 249, 185, 39, 106, 77, 228, 166, 114, 154, 201, 9, 120, 101, 47, 138, 5, 33, 15, 225, 36, 18, 240, 130, 69, 53, 147, 218, 142, 150, 143, 219, 189, 54, 208, 206, 148, 19, 92, 210, 241, 64, 70, 131, 56, 102, 221, 253, 48, 191, 6, 139, 98, 179, 37, 226, 152, 34, 136, 145, 16, 126, 110, 72, 195, 163, 182, 30, 66, 58, 107, 40, 84, 250, 133, 61, 186, 43, 121, 10, 21, 155, 159, 94, 202, 78, 212, 172, 229, 243, 115, 167, 87, 175, 88, 168, 80, 244, 234, 214, 116, 79, 174, 233, 213, 231, 230, 173, 232, 44, 215, 117, 122, 235, 22, 11, 245, 89, 203, 95, 176, 156, 169, 81, 160, 127, 12, 246, 111, 23, 196, 73, 236, 216, 67, 31, 45, 164, 118, 123, 183, 204, 187, 62, 90, 251, 96, 177, 134, 59, 82, 161, 108, 170, 85, 41, 157, 151, 178, 135, 144, 97, 190, 220, 252, 188, 149, 207, 205, 55, 63, 91, 209, 83, 57, 132, 60, 65, 162, 109, 71, 20, 42, 158, 93, 86, 242, 211, 171, 68, 17, 146, 217, 35, 32, 46, 137, 180, 124, 184, 38, 119, 153, 227, 165, 103, 74, 237, 222, 197, 49, 254, 24, 13, 99, 140, 128, 192, 247, 112, 7]
ALOG_TABLE = [1, 3, 5, 15, 17, 51, 85, 255, 26, 46, 114, 150, 161, 248, 19, 53, 95, 225, 56, 72, 216, 115, 149, 164, 247, 2, 6, 10, 30, 34, 102, 170, 229, 52, 92, 228, 55, 89, 235, 38, 106, 190, 217, 112, 144, 171, 230, 49, 83, 245, 4, 12, 20, 60, 68, 204, 79, 209, 104, 184, 211, 110, 178, 205, 76, 212, 103, 169, 224, 59, 77, 215, 98, 166, 241, 8, 24, 40, 120, 136, 131, 158, 185, 208, 107, 189, 220, 127, 129, 152, 179, 206, 73, 219, 118, 154, 181, 196, 87, 249, 16, 48, 80, 240, 11, 29, 39, 105, 187, 214, 97, 163, 254, 25, 43, 125, 135, 146, 173, 236, 47, 113, 147, 174, 233, 32, 96, 160, 251, 22, 58, 78, 210, 109, 183, 194, 93, 231, 50, 86, 250, 21, 63, 65, 195, 94, 226, 61, 71, 201, 64, 192, 91, 237, 44, 116, 156, 191, 218, 117, 159, 186, 213, 100, 172, 239, 42, 126, 130, 157, 188, 223, 122, 142, 137, 128, 155, 182, 193, 88, 232, 35, 101, 175, 234, 37, 111, 177, 200, 67, 197, 84, 252, 31, 33, 99, 165, 244, 7, 9, 27, 45, 119, 153, 176, 203, 70, 202, 69, 207, 74, 222, 121, 139, 134, 145, 168, 227, 62, 66, 198, 81, 243, 14, 18, 54, 90, 238, 41, 123, 141, 140, 143, 138, 133, 148, 167, 242, 13, 23, 57, 75, 221, 124, 132, 151, 162, 253, 28, 36, 108, 180, 199, 82, 246, 1]

def multGF256(a, b):
    if (a == 0) or (b == 0): return 0
    else: return ALOG_TABLE[(LOG_TABLE[a] + LOG_TABLE[b]) % 255]

# ============================================================================
# 2. PyTorch Layers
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
        # Convert branch-2 logits to probabilities before XOR recombination.
        probs_intermediate = F.softmax(logits_intermediate, dim=1) 
        p2 = probs_rin[:, self.mapping_indices]
        res = torch.einsum('bj,bjk->bk', probs_intermediate, p2)
        return res

class MultiLayer(nn.Module):
    def __init__(self, classes=256):
        super(MultiLayer, self).__init__()
        # Gather table for alpha-dependent GF(256) recombination.
        gather_table = np.zeros((classes, classes), dtype=np.int64)
        for alpha in range(classes):
            for decoded_val in range(classes):
                encoded_val = multGF256(decoded_val, alpha) 
                gather_table[alpha, decoded_val] = encoded_val
        
        self.register_buffer('gather_table', torch.from_numpy(gather_table))

    def forward(self, xor_output_probs, alpha_labels):
        if alpha_labels.dim() == 2: 
            alpha_indices = alpha_labels.argmax(dim=1)
        else:
            alpha_indices = alpha_labels

        batch_indices = self.gather_table[alpha_indices] 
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
    
# ==========================================



# Task 3
# ============================================================================
# Slot Attention Module
# ============================================================================
class SlotAttention(nn.Module):
    def __init__(self, num_slots, dim, iters=3, eps=1e-8, hidden_dim=128):
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)

        self.norm_input = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, dim)
        )

    def forward(self, inputs, slots):
        b, n, d = inputs.shape
        inputs = self.norm_input(inputs)
        
        k = self.to_k(inputs) 
        v = self.to_v(inputs) 

        for _ in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots) 

            dots = torch.einsum('bid,bjd->bij', q, k) * self.scale
            attn = dots.softmax(dim=1) + self.eps 
            attn_norm = attn / attn.sum(dim=-1, keepdim=True)
            
            updates = torch.einsum('bjn,bnd->bjd', attn_norm, v) 
            
            slots = self.gru(
                updates.reshape(-1, d),
                slots_prev.reshape(-1, d)
            )
            slots = slots.reshape(b, -1, d)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        return slots

# ============================================================================
# Helper Layers
# ============================================================================
class MultiLayer(nn.Module):
    def __init__(self, classes=256):
        super(MultiLayer, self).__init__()
        gather_table = np.zeros((classes, classes), dtype=np.int64)
        for alpha in range(classes):
            for decoded_val in range(classes):
                encoded_val = multGF256(decoded_val, alpha) 
                gather_table[alpha, decoded_val] = encoded_val
        self.register_buffer('gather_table', torch.from_numpy(gather_table))

    def forward(self, xor_output_probs, alpha_indices):
        if alpha_indices.dim() == 2: 
            alpha_indices = alpha_indices.argmax(dim=1)
        batch_indices = self.gather_table[alpha_indices] 
        final_probs = xor_output_probs.gather(1, batch_indices)
        return final_probs

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

# ============================================================================
# Sub-Components
# ============================================================================
class LiteBackbone(nn.Module):
    def __init__(self, input_length=15000):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv1d(1, 32, kernel_size=64, stride=4, padding=30), nn.BatchNorm1d(32), nn.GELU())
        self.layer2 = nn.Sequential(nn.Conv1d(32, 64, kernel_size=32, stride=4, padding=14), nn.BatchNorm1d(64), nn.GELU())
        self.layer3 = nn.Sequential(nn.Conv1d(64, 128, kernel_size=16, stride=2, padding=7), nn.BatchNorm1d(128), nn.GELU())
        self.layer4 = nn.Sequential(nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(256), nn.GELU())

    def forward(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

class BetaMLPHead(nn.Module):
    def __init__(self, in_channels=256, hidden_dim=1024, output_dim=256):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1) 
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        x = self.pool(x)
        x = self.mlp(x)
        return x

# ============================================================================
# Hybrid Model with Slot Attention (Fixed Queries)
# ============================================================================
class ASCADv2_Hybrid_Model_Slot(nn.Module):
    def __init__(self, input_length=15000, use_pe=False):
        super().__init__()
        
        # 1. Backbones
        self.backbone_main = LiteBackbone(input_length) 
        self.backbone_beta = LiteBackbone(input_length) 
        
        dim_hidden = 256
        num_slots = 16  # One slot per AES byte.
        slot_iters = 12  # Iterative slot-refinement steps.
        num_slot_layers = 3

        # 2. Main Branch (Target): Slot Attention
        self.pos_encoder = PositionalEncoding(dim_hidden, max_len=1000)
        self.use_pe = use_pe
        
        # Slot Attention Module
        self.slot_layers = nn.ModuleList([
            SlotAttention(
            num_slots=num_slots, 
            dim=dim_hidden, 
            iters=slot_iters, 
            hidden_dim=dim_hidden
        )
        for _ in range(num_slot_layers)])
        
        # Fixed Learnable Queries (Initial Slots)
        self.byte_queries = nn.Parameter(torch.randn(1, num_slots, dim_hidden))
        
        # Prediction Heads for each byte
        self.head_main = nn.Linear(dim_hidden, 256)
        
        # 3. Beta Branch (Mask): CNN + MLP
        self.head_beta = BetaMLPHead(in_channels=256, hidden_dim=1024, output_dim=256)
        
        # 4. Recombination Layers
        self.multi_layer = MultiLayer(classes=256)
        all_maps = np.zeros((256, 256), dtype=np.int64)
        for i in range(256):
            for j in range(256):
                all_maps[i, i ^ j] = j
        self.register_buffer('xor_indices', torch.from_numpy(all_maps))

    def forward(self, x, alpha_val):
        if x.dim() == 3 and x.shape[2] == 1:
            x = x.permute(0, 2, 1) 
            
        batch_size = x.size(0)
        
        # --- Beta Path (CNN Only) ---
        f_beta_raw = self.backbone_beta(x) 
        logits_beta = self.head_beta(f_beta_raw) 
        prob_beta = F.softmax(logits_beta, dim=-1)

        # --- Main Path (Slot Attention) ---
        f_main_raw = self.backbone_main(x)   
        f_m = f_main_raw.permute(0, 2, 1) # (B, L, 256)
        if self.use_pe:
            f_m = self.pos_encoder(f_m)
        
        # 1. Initialize slots.
        current_slots = self.byte_queries.repeat(batch_size, 1, 1)
        
        # 2. Apply stacked slot-attention layers.
        for layer in self.slot_layers:
            current_slots = layer(f_m, current_slots) 
            
        slots_out = current_slots
        
        logits_main = self.head_main(slots_out) # (B, 16, 256)
        prob_main = F.softmax(logits_main, dim=-1)
        
        # --- XOR Recombination ---
        prob_beta_exp = prob_beta.unsqueeze(1).expand(-1, 16, -1)
        
        B, N, C = prob_main.shape
        p1 = prob_main.reshape(B*N, C)
        p2 = prob_beta_exp.reshape(B*N, C)
        
        p2_permuted = p2[:, self.xor_indices] 
        prob_xor = torch.einsum('bj,bjk->bk', p1, p2_permuted)
        
        # --- Alpha Recombination ---
        if alpha_val.dim() == 2:
            alpha_idx = alpha_val.argmax(dim=1)
        else:
            alpha_idx = alpha_val
            
        alpha_idx_exp = alpha_idx.unsqueeze(1).expand(-1, 16).reshape(B*N)
        
        prob_final_flat = self.multi_layer(prob_xor, alpha_idx_exp)
        
        prob_final = prob_final_flat.view(B, N, C)
        outputs_list = [prob_final[:, k, :] for k in range(16)]
        
        return outputs_list, prob_beta
