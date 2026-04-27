import h5py
import numpy as np

file_path = "data/ascadv2-extracted.h5"

def print_h5_structure(group, indent=""):
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Dataset):
            print(f"{indent}- Dataset: {key} (shape: {item.shape}, dtype: {item.dtype})")
            if item.dtype.names is not None:
                print(f"{indent}  Fields: {item.dtype.names}")
                # Print first record
                first = item[0]
                for fname in item.dtype.names:
                    val = first[fname]
                    if hasattr(val, 'shape'):
                        print(f"{indent}    {fname}: shape={val.shape}, sample={val[:min(5, len(val))]}")
                    else:
                        print(f"{indent}    {fname}: value={val}")
        elif isinstance(item, h5py.Group):
            print(f"{indent}+ Group: {key}")
            print_h5_structure(item, indent + "  ")

if __name__ == "__main__":
    print(f"Inspecting: {file_path}")
    with h5py.File(file_path, 'r') as f:
        print_h5_structure(f)
