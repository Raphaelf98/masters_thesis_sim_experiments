import numpy as np
import sys
import os

# Usage: python check_npy.py path/to/file.npy
if len(sys.argv) < 2:
    print("Usage: python check_npy.py <path_to_npy_file>")
    sys.exit(1)

npy_path = sys.argv[1]

if not os.path.exists(npy_path):
    print(f"File not found: {npy_path}")
    sys.exit(1)

try:
    data = np.load(npy_path, allow_pickle=True)
    print(f"Loaded .npy file: {npy_path}")
    print(f"Type: {type(data)}")
    if isinstance(data, np.ndarray):
        print(f"Shape: {data.shape}")
        print(f"Dtype: {data.dtype}")
        if data.size < 20:
            print("Contents:")
            print(data)
        else:
            print("Sample contents (first 5 items):")
            print(data[:5])
    else:
        print("Contents:")
        print(data)
except Exception as e:
    print(f"Failed to load .npy file: {e}")