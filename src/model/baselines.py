import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# ==============================================================================
# GF(2^8) Arithmetic for Analytic Recombination Layer
# ==============================================================================
def _gf256_mul(a, b):
    p = 0
    for _ in range(8):
        if b & 1: p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi: a ^= 0x1B
        b >>= 1
    return p

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # All conv layers use bias=True to match exact parameter count from the paper
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=11, stride=stride, padding=5, bias=True)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=11, stride=1, padding=5, bias=True)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

class ResNetStem(nn.Module):
    def __init__(self, output_sequence=False):
        super().__init__()
        self.output_sequence = output_sequence
        self.conv0 = nn.Conv1d(1, 16, kernel_size=11, stride=1, padding=5, bias=True)
        
        channels = [16, 32, 64, 128, 256, 256, 256, 256, 256]
        
        layers = []
        in_ch = 16
        for i, out_ch in enumerate(channels):
            stride = 1 if i == 0 else 2
            layers.append(ResBlock(in_ch, out_ch, stride=stride))
            in_ch = out_ch
            
        self.stem = nn.Sequential(*layers)
        
        if not self.output_sequence:
            self.pool_flat = nn.Sequential(
                nn.AvgPool1d(4),
                nn.Flatten()
            )

    def forward(self, x):
        x = self.conv0(x)
        x = self.stem(x)
        if not self.output_sequence:
            x = self.pool_flat(x)
        return x

class LeafMLP(nn.Module):
    """Leaf MLP branch ( Figure 17):
       Dense(3584 -> 1024) -> ReLU + BN -> Dense(1024 -> num_classes) -> Softmax
        2 Softmax  CrossEntropyLoss 
    """
    def __init__(self, in_features=3584, num_classes=256):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 1024, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, num_classes, bias=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.bn(x)
        logits = self.fc2(x)
        return logits

class MultiResNetSCA_1(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ResNetStem()
        
        # 34 Branches: 1 rm (256 class), 1 rout (256 class), 16 maskedState (256 class), 16 p (16 class)
        # Which means 18 branches of 256 classes, 16 branches of 16 classes.
        self.branches_256 = nn.ModuleList([LeafMLP(num_classes=256) for _ in range(18)])
        self.branches_16 = nn.ModuleList([LeafMLP(num_classes=16) for _ in range(16)])
        
    def forward(self, x):
        features = self.stem(x)
        out_256 = [branch(features) for branch in self.branches_256]
        out_16 = [branch(features) for branch in self.branches_16]
        # returns list of 34 tensors
        return out_256 + out_16

class MultiResNetSCA_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ResNetStem()
        # 18 Branches: 1 rm, 1 rout, 16 maskedState (all 256 class)
        self.branches_256 = nn.ModuleList([LeafMLP(num_classes=256) for _ in range(18)])
        
    def forward(self, x):
        features = self.stem(x)
        out_256 = [branch(features) for branch in self.branches_256]
        return out_256

# ==============================================================================
# Model-3: Multi-Task Set Transformer (Heavy CNN + PMA)
# ==============================================================================

class MAB(nn.Module):
    def __init__(self, dim_Q, dim_K, dim_V, num_heads, ln=False, dropout=0.1):
        super(MAB, self).__init__()
        self.dim_V = dim_V
        self.num_heads = num_heads
        self.fc_q = nn.Linear(dim_Q, dim_V)
        self.fc_k = nn.Linear(dim_K, dim_V)
        self.fc_v = nn.Linear(dim_K, dim_V)
        if ln:
            self.ln0 = nn.LayerNorm(dim_V)
            self.ln1 = nn.LayerNorm(dim_V)
        self.fc_o = nn.Linear(dim_V, dim_V)
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K):
        Q_ = self.fc_q(Q)
        K_ = self.fc_k(K)
        V_ = self.fc_v(K)
        dim_split = self.dim_V // self.num_heads
        Q_ = torch.cat(Q_.split(dim_split, 2), 0)
        K_ = torch.cat(K_.split(dim_split, 2), 0)
        V_ = torch.cat(V_.split(dim_split, 2), 0)
        A = torch.softmax(Q_.bmm(K_.transpose(1, 2)) / math.sqrt(self.dim_V), 2)
        A = self.dropout(A)
        O = torch.cat((Q_ + A.bmm(V_)).split(Q.size(0), 0), 2)
        O = O if getattr(self, 'ln0', None) is None else self.ln0(O)
        O = O + F.relu(self.fc_o(O))
        O = self.dropout(O)
        O = O if getattr(self, 'ln1', None) is None else self.ln1(O)
        return O

class SAB(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, ln=False, dropout=0.1):
        super(SAB, self).__init__()
        self.mab = MAB(dim_in, dim_in, dim_out, num_heads, ln=ln, dropout=dropout)
    def forward(self, X):
        return self.mab(X, X)

class PMA(nn.Module):
    def __init__(self, dim, num_heads, num_seeds, ln=False, dropout=0.1):
        super(PMA, self).__init__()
        self.S = nn.Parameter(torch.Tensor(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, ln=ln, dropout=dropout)
    def forward(self, X):
        return self.mab(self.S.repeat(X.size(0), 1, 1), X)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x is (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class MultiSetTransformerSCA_3(nn.Module):
    """
    Model-3: Competes with Model-2 setting. Employs a Set Transformer on top of the 
    full Deep ASSNI ResNetStem. No Positional Encoding (implicitly treats the sequence 
    as an unordered Set to bypass Shuffle). Dropout added. 4 SAB layers.
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        self.set_encoder = nn.Sequential(
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1)
        )
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=18, ln=True, dropout=0.1)
        self.classifiers = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        
        encoded_set = self.set_encoder(features)
        aggregated = self.set_decoder(encoded_set)  # (B, 18, 256)
        
        out_256 = [self.classifiers[i](aggregated[:, i, :]) for i in range(18)]
        return out_256

class MultiSetTransformerSCA_4(nn.Module):
    """
    Model-4: Same as Model-3, but WITH Positional Encoding injected before the Set Encoder.
    This explicitely provides time-step awareness to the attention mechanism, allowing us 
    to investigate if sequence structure retention is important under the Shuffle countermeasure.
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        self.pe = PositionalEncoding(d_model=feature_dim, max_len=100)
        self.set_encoder = nn.Sequential(
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1),
            SAB(dim_in=feature_dim, dim_out=feature_dim, num_heads=8, ln=True, dropout=0.1)
        )
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=18, ln=True, dropout=0.1)
        self.classifiers = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        # Positional Encoding injected
        features = self.pe(features)
        
        encoded_set = self.set_encoder(features)
        aggregated = self.set_decoder(encoded_set)  # (B, 18, 256)
        
        out_256 = [self.classifiers[i](aggregated[:, i, :]) for i in range(18)]
        return out_256

class MultiSetTransformerSCA_5(nn.Module):
    """
    Model-5: Minimal Set Transformer WITHOUT Positional Encoding and WITHOUT SAB layers.
    Removes the global token-mixing of SAB to directly use the 18 Seeds in PMA 
    to fish for features across the raw 58-token sequence. No dropout, No PE.
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        # Direct PMA pooling without internal set encoder mixing and without dropout
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=18, ln=True, dropout=0.0)
        self.classifiers = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        
        # Directly bypass encoded_set mixing
        aggregated = self.set_decoder(features)  # (B, 18, 256)
        
        out_256 = [self.classifiers[i](aggregated[:, i, :]) for i in range(18)]
        return out_256

class MultiSetTransformerSCA_6(nn.Module):
    """
    Model-6: Minimal Set Transformer WITH Positional Encoding but WITHOUT SAB layers.
    Tests whether pristine Positional Encoding (unadulterated by multiple SAB mixings)
    empowers the 18 Seeds to accurately locate temporal features like alpha against Shuffle.
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        self.pe = PositionalEncoding(d_model=feature_dim, max_len=100)
        # Direct PMA pooling without internal set encoder mixing and without dropout
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=18, ln=True, dropout=0.0)
        self.classifiers = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        # Inject PE directly onto raw tokens
        features = self.pe(features)
        
        # Directly bypass encoded_set mixing
        aggregated = self.set_decoder(features)  # (B, 18, 256)
        
        out_256 = [self.classifiers[i](aggregated[:, i, :]) for i in range(18)]
        return out_256

class MultiSetTransformerSCA_7(nn.Module):
    """
    Model-7: Competes with Model-1 setting (34 branches: Byte Order + Permutation).
    Minimal Set Transformer, NO SAB, NO Positional Encoding.
    Tests if PMA (34 seeds) can explicitly decouple and predict both the logical byte-order 
    leakage and the translation-matrix (Shuffle sequence) purely via content matching.
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        # Direct PMA pooling for 34 tasks (1 rm, 1 rout, 16 sbox_m, 16 perm)
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=34, ln=True, dropout=0.0)
        self.classifiers_256 = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])
        self.classifiers_16  = nn.ModuleList([nn.Linear(feature_dim, 16) for _ in range(16)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        
        aggregated = self.set_decoder(features)  # (B, 34, 256)
        
        out_256 = [self.classifiers_256[i](aggregated[:, i, :]) for i in range(18)]
        out_16  = [self.classifiers_16[i](aggregated[:, i+18, :]) for i in range(16)]
        return out_256 + out_16

class MultiSetTransformerSCA_8(nn.Module):
    """
    Model-8: Competes with Model-1 setting (34 branches: Byte Order + Permutation).
    Minimal Set Transformer, NO SAB, WITH Positional Encoding.
    Tests if absolute Positional Encoding provides an excessive advantage when 
    the model is explicitly tasked to map out the translation-matrix (Shuffle sequence).
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        self.pe = PositionalEncoding(d_model=feature_dim, max_len=100)
        # Direct PMA pooling for 34 tasks
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=34, ln=True, dropout=0.0)
        self.classifiers_256 = nn.ModuleList([nn.Linear(feature_dim, 256) for _ in range(18)])
        self.classifiers_16  = nn.ModuleList([nn.Linear(feature_dim, 16) for _ in range(16)])

    def forward(self, x):
        features = self.backbone(x)            # (B, 256, 58)
        features = features.permute(0, 2, 1)   # (B, 58, 256)
        
        features = self.pe(features)
        aggregated = self.set_decoder(features)  # (B, 34, 256)
        
        out_256 = [self.classifiers_256[i](aggregated[:, i, :]) for i in range(18)]
        out_16  = [self.classifiers_16[i](aggregated[:, i+18, :]) for i in range(16)]
        return out_256 + out_16

# ==============================================================================
# Model-9: End-to-End Scheme-Aware Attack (Plan B)
# ==============================================================================

class DifferentiableRecombination(nn.Module):
    """
    Analytic Probability Recombination Layer (0 learnable parameters / Numerical Safe Version).
    Implements the exact cryptographic unmasking using Log-Sum-Exp to prevent Float32 Underflow.
      
    Given predicted LOGITS for M, alpha, beta:
      log P(Y=y) = logsumexp_b (log P(beta=b) + log P(M = y ^ b))
      log P(Z=z) = logsumexp_a (log P(alpha=a) + log P(Y = a * z))
    """
    def __init__(self):
        super().__init__()
        # 1. Precompute XOR lookup: xor_idx[y, b] = y ^ b
        xor_idx = torch.zeros(256, 256, dtype=torch.long)
        for y in range(256):
            for b_val in range(256):
                xor_idx[y, b_val] = y ^ b_val
        self.register_buffer('xor_idx', xor_idx)
        
        # 2. Precompute GF256 MUL lookup: mul_idx[a, z] = a * z
        mul_idx = torch.zeros(256, 256, dtype=torch.long)
        for a in range(256):
            for z in range(256):
                mul_idx[a, z] = _gf256_mul(a, z)
        self.register_buffer('mul_idx', mul_idx)

    def forward(self, logits_m, logits_alpha, logits_beta):
        """ All inputs are Raw Logits. Shape: (B, 256) """
        B = logits_m.size(0)
        
        # 1. Physical Sanity Constraints
        # In AES masking, alpha belongs to GF(2^8)* so it is strictly non-zero.
        # We must mask it out to prevent the network from exploiting a=0 singularity 
        # (which maps all z to 0 and breaks probability conservation).
        mask = torch.zeros_like(logits_alpha)
        mask[:, 0] = -1e9
        
        # Convert logits to stable log-probabilities
        log_p_m = F.log_softmax(logits_m, dim=-1)
        log_p_a = F.log_softmax(logits_alpha + mask, dim=-1)
        log_p_b = F.log_softmax(logits_beta, dim=-1)
        
        # Step 1: log P(Y=y) = logsumexp_b (log P(beta=b) + log P(M=y^b))
        idx_xor = self.xor_idx.unsqueeze(0).expand(B, -1, -1)     # (B, 256_y, 256_b)
        log_p_m_exp = log_p_m.unsqueeze(1).expand(-1, 256, -1)    # (B, 256_y, 256_m)
        log_M_xor = torch.gather(log_p_m_exp, 2, idx_xor)         # (B, 256_y, 256_b)
        
        log_p_b_exp = log_p_b.unsqueeze(1)                        # (B, 1, 256_b)
        log_Y_inner = log_M_xor + log_p_b_exp                     # (B, 256_y, 256_b)
        
        # Numerically stable reduction over b (dim 2)
        log_p_y = torch.logsumexp(log_Y_inner, dim=2)             # (B, 256_y)
        
        # Step 2: log P(Z=z) = logsumexp_a (log P(alpha=a) + log P(Y = a * z))
        idx_mul = self.mul_idx.unsqueeze(0).expand(B, -1, -1)     # (B, 256_a, 256_z)
        log_p_y_exp = log_p_y.unsqueeze(1).expand(-1, 256, -1)    # (B, 256_a, 256_y)
        log_M_mul = torch.gather(log_p_y_exp, 2, idx_mul)         # (B, 256_a, 256_z)
        
        log_p_a_exp = log_p_a.unsqueeze(-1)                       # (B, 256_a, 1) -> broadcasts over z
        log_Z_inner = log_M_mul + log_p_a_exp                     # (B, 256_a, 256_z)
        
        # Numerically stable reduction over a (dim 1)
        log_p_z = torch.logsumexp(log_Z_inner, dim=1)             # (B, 256_z)
        
        # Finally, strictly enforce valid Log Probability Distribution (Sum 1)
        # NLLLoss assumes strict log-normalized spaces.
        log_p_z_norm = F.log_softmax(log_p_z, dim=-1)
        
        return log_p_z_norm

class MultiSetTransformerSCA_9(nn.Module):
    """Model-9: The Ultimate Scheme-Aware Analytic Model for ASCADv2.
    
    Architecture (Information Bottleneck + Analytic Recombination):
      - CNN Backbone -> PMA extracts 18 agnostic seed features.
      - 18 Independent Linear Classifiers -> predict raw probabilities for 
        alpha, beta, and the 16 MASKED SBoxes M_i = alpha * SBox(i) ^ beta.
      - ZERO parameters after this point.
      - Analytic layer recombines P(M_i), P(alpha), P(beta) -> P(SBox).
    """
    def __init__(self, input_length=15000):
        super().__init__()
        self.backbone = ResNetStem(output_sequence=True)
        feature_dim = 256
        self.set_decoder = PMA(dim=feature_dim, num_heads=8, num_seeds=18, ln=True, dropout=0.0)
        
        # Linear Extractors for the 3 distinct side-channel leakages
        self.alpha_head = nn.Linear(feature_dim, 256)
        self.beta_head = nn.Linear(feature_dim, 256)
        self.masked_sbox_heads = nn.ModuleList([
            nn.Linear(feature_dim, 256) for _ in range(16)
        ])
        
        # The zero-parameter math layer
        self.recombinator = DifferentiableRecombination()

    def forward(self, x):
        features = self.backbone(x)
        features = features.permute(0, 2, 1)
        aggregated = self.set_decoder(features)   # (B, 18, 256)
        
        # 1. Independent Probability Distributions of Leakages
        alpha_logits = self.alpha_head(aggregated[:, 0, :])
        beta_logits = self.beta_head(aggregated[:, 1, :])
        
        # 2. Recombination (In Log-Space)
        sbox_log_probs = []
        for i in range(16):
            m_logits = self.masked_sbox_heads[i](aggregated[:, i + 2, :])
            
            # Pure info-theoretic mixing using Log-Sum-Exp (Immune to underflow)
            log_p_z = self.recombinator(m_logits, alpha_logits, beta_logits)
            sbox_log_probs.append(log_p_z)
            
        return alpha_logits, beta_logits, sbox_log_probs


if __name__ == "__main__":
    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    m1 = MultiResNetSCA_1()
    m2 = MultiResNetSCA_2()
    m3 = MultiSetTransformerSCA_3()
    m4 = MultiSetTransformerSCA_4()
    m5 = MultiSetTransformerSCA_5()
    m6 = MultiSetTransformerSCA_6()
    m7 = MultiSetTransformerSCA_7()
    m8 = MultiSetTransformerSCA_8()
    m9 = MultiSetTransformerSCA_9()
    
    print("MultiResNetSCA-1 Total Params   :", count_params(m1))
    print("MultiResNetSCA-2 Total Params   :", count_params(m2))
    print("MultiSetTransformerSCA-3 Params :", count_params(m3))
    print("MultiSetTransformerSCA-4 Params :", count_params(m4))
    print("MultiSetTransformerSCA-5 Params :", count_params(m5))
    print("MultiSetTransformerSCA-6 Params :", count_params(m6))
    print("MultiSetTransformerSCA-7 Params :", count_params(m7))
    print("MultiSetTransformerSCA-8 Params :", count_params(m8))
    print("MultiSetTransformerSCA-9 Params :", count_params(m9))
    
    # Simple forward pass
    x = torch.randn(2, 1, 15000)
    out1 = m1(x)
    out9 = m9(x)
    print(f"M1 Output Branches: {len(out1)}")
    alpha_l, beta_l, sbox_lps = out9
    print(f"M9 Output: alpha_logits={alpha_l.shape}, beta_logits={beta_l.shape}, sbox_log_probs={len(sbox_lps)}x{sbox_lps[0].shape}")
