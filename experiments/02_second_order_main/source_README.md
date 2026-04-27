# Experiment 2, 3, 4, 5  Hybrid CNN & Slot Attention Models

This directory contains four experiments (Exp 25) that progressively explore different architectural choices for multi-task side-channel analysis on ASCADv2. All share the same `model.py` (which includes both the `ASCADv2_MultiTask_Whole_Model` used in Exp 2/3 and the `ASCADv2_Hybrid_Model_Slot` used in Exp 4/5) and the same dataset pipeline, but differ in model architecture, training configuration, and label ordering.

---

## Experiment Overview

| Exp | Model | Architecture | Label Order | PE | Seed | Traces (default) |
|-----|-------|-------------|------------|:---:|-----:|----------------:|
| 2 | CNN+MLP | 2-branch CNN, 16 independent heads | Slot order |  |  | 200,000 |
| 3 | CNN+MLP | Same as Exp 2 | Byte order |  |  | 200,000 |
| 4 | Hybrid+Slot | Dual LiteBackbone + Slot Attention3 | Byte order |  | 3407 | 200,000 |
| 5 | Hybrid+Slot+PE | Same as Exp 4 + Sinusoidal PE | Byte order |  | 3407 | 200,000 |

---

## Architecture A  CNN+MLP (Exp 2 & 3)

**File:** `model.py`  `ASCADv2_MultiTask_Whole_Model`

```
Input traces: (B, trace_len, 1)

 Rin Branch (Mask estimation)
    CNNCore(conv_blocks=1, k=[32], filters=16, strides=5, pool=2)
    Flatten
    DenseCore(dim_rin  256  256, activated=True)
    Softmax  prob_rin  (B, 256)

 Trunk Branch (Target extraction)
    CNNCore(conv_blocks=2, k=[11,11], filters=16, strides=1, pool=2)
    Flatten
    DenseCore(dim_trunk  256  256)  16    16 independent heads
    logits_inter (B, 256)  16

 XOR Recombination
    softmax(logits_inter)  prob_rin  (probabilistic XOR)

 GF256 Recombination
    gather(prob_xor, alpha)             (inverse GF256 mult)

 Output: prob_final (B, 256)  16
```

### Parameter Count  Architecture A

> **Critical note:** This model's trunk branch has **16 independent heads**, and the CNN backbone produces a high-dimensional feature (`trunk_dim = 16  2728 = 43,648`), not 256. A naive count that mistakes the head's *output* dimension (256) for its *input* dimension would severely underestimate the parameter count.

| Component | Shape | Params |
|-----------|------:|-------:|
| Rin CNN: Conv1d(116, k=32, s=5) + BN | (16,1,32) | ~560 |
| Rin DenseCore: Linear(dim_rin256) + BN + SELU | (256, dim_rin) | ~dim_rin  256  **4.49 M** (dim_rin17,472) |
| Rin DenseCore: Linear(256256) + BN + SELU | (256, 256) | 65,792 |
| Rin DenseCore: Linear(256256) | (256, 256) | 65,792 |
| Rin Softmax |  | 0 |
| Trunk CNN: Conv1d(116, k=11) + BN + Pool | (16,1,11) | 1,760 |
| Trunk CNN: Conv1d(1616, k=11) + BN + Pool | (16,16,11) | 28,192 |
| Trunk: Flatten |  | 0 |
| **Per Trunk Head** (dim_trunk=43,648): | | |
|  Linear(43648256) | (256, 43648) | **11,181,952** |
|  Linear(256256) | (256, 256) | 65,792 |
|  Linear(256256) | (256, 256) | 65,792 |
| **Trunk Head  16 (independent)** |  | **16  180.6 M** |
| XorLayer buffers | 25624 | ~512 KB (non-trainable) |
| MultiLayer gather_table | 2568 | ~512 KB (non-trainable) |
| **Total trainable** |  | **~185 M** |

> The parameter table above originally used a **wrong shape `(256, dim_trunk)`**  the transpose of the actual Linear weight `(out_features, in_features) = (256, 43648)`. Combined with treating `dim_trunk` as 256 (confusing it with the head's *output* dimension), this caused a ~150 parameter underestimation (~1.19 M vs actual ~185 M).

### VRAM Usage  Architecture A (Exp 2/3)

With batch size 512 (RMSprop optimizer, BS=1024 in train script):

| Memory Component | Estimate (BS=512) |
|-----------------|-----------------:|
| Parameters (FP32) | ~740 MB |
| Gradients (FP32) | ~740 MB |
| Optimizer states (RMSprop) | ~740 MB |
| **Model state** | **~2.22 GB** |
| Activations (trace_len=10912, 2 CNN branches) | ~120 MB |
| Feature maps + head intermediates | ~80 MB |
| **Peak total (BS=512, FP32)** | **~2.5 GB** |

RMSprop (first-order optimizer) stores 1 extra state per parameter, same as SGD. Using AMP can reduce peak memory to **~1.01.2 GB**.

---

## Architecture B  Hybrid Slot Attention (Exp 4 & 5)

**File:** `model.py`  `ASCADv2_Hybrid_Model_Slot`

```
Input traces: (B, trace_len, 1)

 Main Branch (Target byte extraction)
    LiteBackbone  (B, 256, ~234)
    Permute  (B, ~234, 256)
    (Optional) PositionalEncoding  (B, ~234, 256)
    SlotAttention  3 (16 slots, 12 iters, hidden=256)
    Linear(256256)  (B, 16, 256)  softmax  prob_main

 Beta Branch (Mask / rin estimation)
    LiteBackbone  (B, 256, ~234)
    AdaptiveAvgPool1d(1)
    MLP(2561024256) + BN + GELU
    Softmax  prob_beta  (B, 256)

 XOR Recombination
    prob_main  prob_beta  (probabilistic XOR)

 GF256 Recombination
    gather(prob_xor, alpha)

 Output: prob_final (B, 256)  16
```

### Parameter Count  Architecture B

| Component | Params |
|-----------|-------:|
| LiteBackbone  2 | 362,944  2 = 725,888 |
| PositionalEncoding (only Exp 5) | 256  1000  2 = 512,000 |
| SlotAttention  1 (16 slots, dim=256, iters=12, hidden=256) | 1,052,672 |
| SlotAttention  3 | 1,052,672  3 = 3,158,016 |
| byte_queries (learnable slots) | 1  16  256 = 4,096 |
| head_main (Linear) | 256  256 = 65,536 |
| BetaMLPHead (2561024256) | 2561024 + 1024 + 1024256 + 256 = 525,312 |
| XorLayer buffers (non-trainable) | ~512 KB |
| MultiLayer gather_table (non-trainable) | ~512 KB |
| **Exp 4 Total trainable** | **~4.48 M** |
| **Exp 5 Total trainable** | **~4.99 M** |

> **Note:** The above counts include only the `ASCADv2_Hybrid_Model_Slot` model. The `ASCADv2_MultiTask_Whole_Model` (Exp 2/3) has ~1.19 M parameters.

### VRAM Usage  Architecture B (Exp 4/5)

With batch size 512 (AdamW optimizer):

| Memory Component | Estimate (BS=512) |
|-----------------|-----------------:|
| Parameters (FP32) | ~18 MB |
| Gradients | ~18 MB |
| Optimizer states (AdamW, 2) | ~36 MB |
| **Model state** | **~72 MB** |
| Slot Attention activations (iters=12, 3 layers) | ~400 MB |
| LiteBackbone + feature maps | ~60 MB |
| **Peak total (BS=512, FP32)** | **~1.2 GB** |

Using mixed-precision (AMP) can reduce peak memory to **~350450 MB** with the same batch size.

---

## Slot Attention  Design Rationale

The Slot Attention module is adapted from [Locatello et al., 2020]. Key differences from Set Transformer SAB:

| Feature | SAB (Set Transformer) | Slot Attention (Exp 4/5) |
|---------|----------------------|--------------------------|
| Attention target | Slots attend to set elements | **Set elements attend to slots** (softmax over slots) |
| Competition | Soft, all slots see all elements | **Hard, each element picks one slot** |
| Slot initialization | Xavier-uniform | Xavier-normal (independent per slot) |
| Update mechanism | Residual MLP | **GRU + residual MLP** |
| Iterative refinement | Single pass | **12 iterations** per layer |
| Use case | Set encoding | **Clustering / binding** |

In the SCA context, each of the 16 slots is initialized to represent one AES byte. After 12 GRU iterations, the slot's representation has aggregated the most relevant trace features for that byte's leakage. The fixed slot initialization means slot 0 consistently maps to byte position 0 (enforced alignment), unlike Exp 1's learned PMA seeds.

---

## Training Scripts

### `train_task2_3.py`  Exp 2 & 3

```bash
# Exp 2: slot-order labels, 200K traces
python train_task2_3.py --slot_order true --num_traces 200000

# Exp 3: byte-order labels, 200K traces
python train_task2_3.py --slot_order false --num_traces 200000

# Ablation: 100K traces
python train_task2_3.py --slot_order true --num_traces 100000

# Ablation: 60K traces
python train_task2_3.py --slot_order true --num_traces 60000
```

### `train_task4_5.py`  Exp 4 & 5

```bash
# Exp 4: Slot Attention, no PE, 200K traces
python train_task4_5.py --slot_order false --num_traces 200000 --pe false --seed 3407

# Exp 5: Slot Attention + Positional Encoding, 200K traces
python train_task4_5.py --slot_order false --num_traces 200000 --pe true --seed 3407

# Ablation studies
python train_task4_5.py --slot_order false --num_traces 100000 --pe false --seed 3407
python train_task4_5.py --slot_order false --num_traces 60000 --pe false --seed 3407
python train_task4_5.py --slot_order false --num_traces 100000 --pe true --seed 3407
python train_task4_5.py --slot_order false --num_traces 60000 --pe true --seed 3407
```

---

## Label Ordering

- **Slot order** (`slot_order=True`): `labels = t1[permutation]`  bytes are reordered by the random permutation `p`. This forces the model to first identify which byte is leaking in each slot (slot-order alignment), then recover the key (key rank).
- **Byte order** (`slot_order=False`): `labels = t1`  bytes are in natural AES order. Slot-to-byte alignment is directly learned.

Slot-order labels (Exp 2) add an extra classification subtask (which byte is leaking) on top of key recovery, making it harder than byte-order (Exp 3). The Hybrid Slot Attention models (Exp 4/5) use byte-order labels since the fixed slot initialization already provides alignment.

---

## Checkpoints

| Experiment | Checkpoint Folder | Variants |
|-----------|-------------------|---------|
| Exp 2 | `checkpoints_repro_global_rank_slotorder_True_traces_*` | 60K, 100K, 120K, 160K, 200K |
| Exp 3 | `checkpoints_repro_global_rank_slotorder_False_traces_*` | 60K, 200K |
| Exp 4 | `checkpoints_hybrid_slotoder_False_pe_False_*` | 60K200K, various epochs |
| Exp 5 | `checkpoints_hybrid_slotoder_False_pe_True_*` | 60K200K, various epochs |

Each checkpoint folder contains `train_log.txt`, `verify_log.txt`, `model_best_rank.pth`, and `model_last.pth`.

---

## Files

```
Experiment 2 3 4 5/
 model.py              # ASCADv2_MultiTask_Whole_Model + ASCADv2_Hybrid_Model_Slot
 train_task2_3.py      # Training script for Exp 2 & 3 (CNN+MLP)
 train_task4_5.py      # Training script for Exp 4 & 5 (Hybrid+Slot)
 train.sh              # All experiment launch commands
 checkpoints_repro_*/   # Exp 2/3 model checkpoints
 checkpoints_hybrid_*/ # Exp 4/5 model checkpoints
 train.log             # Training log (Exp 4/5)
 Task5_PE_ON.log       # Experiment 5 training log
 README.md             # (this file)
```
