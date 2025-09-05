import numpy as np
import argparse
import os

def summarize_ap_by_friction(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None, None

    data = np.load(file_path)
    if data.ndim != 4 or data.shape[-1] != 6:
        print(f"Unexpected shape in {file_path}: {data.shape}")
        return None, None

    means = data.mean(axis=(0, 1, 2))  # (6,)
    stds = data.std(axis=(0, 1, 2))    # (6,)
    return means, stds

def print_table(summary_dict):
    friction_coeffs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    header = f"{'Model':<30} | " + " | ".join(f"{mu:.1f}" for mu in friction_coeffs)
    subheader = f"{'':<30} | " + " | ".join(f"{'μ±σ':>8}" for _ in friction_coeffs)
    line = "-" * len(header)

    print("\nGrasp AP (mean ± std) per friction coefficient:")
    print(line)
    print(header)
    print(subheader)
    print(line)

    for model, (means, stds) in summary_dict.items():
        if means is None or stds is None:
            continue
        row = f"{model:<30} | " + " | ".join(f"{m:.3f}±{s:.3f}" for m, s in zip(means, stds))
        print(row)
    print(line)

if __name__ == "__main__":
    results = {
        "ContactGraspNet": "dump_dir/ContactGraspNet/ap_realsense.npy",
        "ContactGraspNetLoss": "dump_dir/ContactGraspNetLoss/ap_realsense.npy",
        "ContactFormer": "dump_dir/ContactFormer/ap_realsense.npy",
        "ContactFormerLoss": "dump_dir/ContactFormerLoss/ap_realsense.npy",
        "OriginalContactGraspNet": "dump_dir/OriginalContactGraspNet/ap_realsense.npy",
        "GSNet": "dump_dir/GSNet/ap_realsense.npy",
    }

    summary = {}
    for name, path in results.items():
        means, stds = summarize_ap_by_friction(path)
        summary[name] = (means, stds)

    print_table(summary)