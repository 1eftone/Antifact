import h5py
import numpy as np
import torch
from torch.utils.data import Dataset



# =================   Dataset =================
class ASCADv2AugmentedDataset(Dataset):
    def __init__(self, file_path, group_name='Profiling_traces', max_samples=None, augment=False):
        self.file_path = file_path
        self.group_name = group_name
        self.augment = augment 
        with h5py.File(file_path, 'r') as f:
            self.total_len = f[group_name]['traces'].shape[0]
            if max_samples: self.total_len = min(self.total_len, max_samples)
        print(f"[{group_name}] Loaded. Augment={augment}")
    
    def __len__(self): return self.total_len
    
    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as f:
            trace_raw = f[self.group_name]['traces'][idx].astype(np.float32)
            label = f[self.group_name]['labels'][idx]['sbox_masked_with_perm']
        
        if self.augment:
            # 1. Random Shift
            shift = np.random.randint(-50, 50)
            if shift > 0:
                trace_raw = np.pad(trace_raw, (shift, 0), mode='constant')[:-shift]
            elif shift < 0:
                trace_raw = np.pad(trace_raw, (0, -shift), mode='constant')[-shift:]
            
            # 2. Add Noise
            noise = np.random.normal(0, 1.0, trace_raw.shape) 
            trace_raw = trace_raw + noise
            
        trace = torch.tensor(trace_raw / 128.0, dtype=torch.float32).unsqueeze(0)
        return trace, torch.tensor(label, dtype=torch.long)


# ============================================================================
# Dataset (Fast RAM, No Norm)
# ============================================================================
class ASCADv2_MultiTask_Dataset_Fast(Dataset):
    def __init__(self, h5_path, partition='training',slot_order=True):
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
        self.slot_order = slot_order

    def __len__(self):
        return self.n_traces

    def __getitem__(self, idx):
        trace = self.traces[idx]
        a_val = self.alphas[idx]
        a_onehot = np.zeros(256, dtype=np.float32)
        a_onehot[a_val] = 1.0
        p_vals = self.perms[idx]
        if self.slot_order:
            labels = self.t1[idx, p_vals]
        else:
            labels = self.t1[idx]
        #labels = self.t1[idx]
        rin_label = self.rin[idx]
        return (torch.from_numpy(trace), torch.from_numpy(a_onehot),
                torch.tensor(labels, dtype=torch.long), torch.tensor(rin_label, dtype=torch.long))

