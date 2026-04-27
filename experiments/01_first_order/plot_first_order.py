import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib.cm as cm
import numpy as np

# Create the directory if it doesn't exist
output_dir = 'results/figures'
os.makedirs(output_dir, exist_ok=True)

models = ['m2', 'm5', 'm6']
model_display_names = {
    'm2': 'MultiResNetSCA',
    'm5': 'CBRM',
    'm6': 'CBRM'
}
base_path = 'results/csv/ge_evolution_{}.csv'
byte_cols = [f'Byte_{i}' for i in range(16)]

# We will use a colormap to get 16 distinct colors
colors = cm.tab20(np.linspace(0, 1, 16))

for model in models:
    file_path = base_path.format(model)
    df = pd.read_csv(file_path)
    
    # Target value < 1.0
    # Find the minimum N_a where all bytes are < 1
    # To be more robust, we find the first time it drops and stays below 1
    idx_ge_1 = df.index[df[byte_cols].max(axis=1) >= 1].tolist()
    if idx_ge_1:
        last_idx = idx_ge_1[-1]
        if last_idx + 1 < len(df):
            req_traces = df.loc[last_idx + 1, 'N_a']
        else:
            req_traces = None # Never stably drops below 1
    else:
        req_traces = df['N_a'].iloc[0]
        
    # If standard 'first time it drops below 1' is preferred, we use:
    req_traces_first = df[df[byte_cols].max(axis=1) < 1]['N_a'].min()
    
    # use first time it drops below 1 for simpler annotation
    req_traces = req_traces_first
    
    max_x = max(250, req_traces * 1.5) if pd.notna(req_traces) else 300
    if max_x > df['N_a'].max():
        max_x = df['N_a'].max()

    plt.figure(figsize=(10, 6))
    
    for i, col in enumerate(byte_cols):
        plt.plot(df['N_a'], df[col], label=f'Byte {i}', color=colors[i], linewidth=1.5, alpha=0.8)
        
    plt.axhline(y=1, color='r', linestyle='--', label='GE = 1')
    
    if pd.notna(req_traces):
        plt.axvline(x=req_traces, color='k', linestyle=':', label=f'All < 1 at {req_traces}')
        plt.scatter(req_traces, 1, color='k', zorder=5)
        text_x = req_traces + (max_x * 0.05)
        plt.annotate(f'{int(req_traces)} traces', 
                     xy=(req_traces, 1), 
                     xytext=(text_x, 40),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
                     fontsize=12, fontweight='bold')
    
    plt.xlabel('Number of Traces ($N_a$)', fontsize=14)
    plt.ylabel('Guessing Entropy (GE)', fontsize=14)
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.title(f'Guessing Entropy Evolution - {model_display_names[model]}', fontsize=16)
    plt.xlim(0, max_x)
    plt.legend(loc='upper right', ncol=4, fontsize='small')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f'ge_{model}.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved {save_path} (Req traces: {req_traces})")
