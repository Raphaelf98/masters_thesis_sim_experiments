import os
import torch
import subprocess
import re

CUDA_VISIBLE_DEVICES = "4"  # or a list of devices "1,3,5"

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]= CUDA_VISIBLE_DEVICES  # Set which GPU(s) torch can see

# Check devices available to torch
print(f"Cuda device(s) exposed to torch: {CUDA_VISIBLE_DEVICES}")
print(f"Count of visible devices: {torch.cuda.device_count()}")  # Should be the count of visible GPUs

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.set_default_device(torch.device("cuda"))
    
    # Create some tensors
    a = torch.ones((1000,1000))
    b = torch.ones((1000,1000)).to(device)
    
    # Both tensors should be on the GPU
    print(f"Tensor devices: {a.device}, {b.device}")

    # Check nvidia-smi
    pid = os.getpid()
    out_str = subprocess.check_output(f"nvidia-smi | grep {pid}", shell=True).decode()
    pattern = r'\|\s+(\d+)\s+N/A\s+N/A\s+(\d+)\s+\w+\s+\w+\s+(\d+MiB)'
    match = re.search(pattern, out_str)
    if match:
        print(f"[nvidia-smi] GPU ID: {match.group(1)}, Process ID: {match.group(2)}, Memory Usage:, {match.group(3)}")
    else:
        print("Could not get output from nvidia-smi")
    
    # Check the GPU usage
    free, total = torch.cuda.mem_get_info(device)
    mem_used_mb = (total - free) / 1024 ** 2
    print(f"[torch] GPU memory used (MB): {mem_used_mb}")

else:
    print("cuda is not available!")