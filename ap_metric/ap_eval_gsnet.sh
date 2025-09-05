#!/bin/bash
# Check for valid input
if [[ "$1" != "--infer" && "$1" != "--eval" ]]; then
  echo "Usage: $0 [--infer | --eval]"
  exit 1
fi
# Set the CUDA device
export CUDA_VISIBLE_DEVICES=1

# Activate the correct Python environment (optional, only if needed)
# source /home/raphael/miniconda3/bin/activate contact_former

# Run the evaluation script
conda run -n graspness_cuda_env python  /home/raphael/thesis/graspness_implementation/test.py \
                                --camera realsense \
                                --dump_dir /home/raphael/thesis/thesis_experiments/ap_metric/dump_dir/GSNet \
                                --checkpoint_path /home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar \
                                --batch_size 1\
                                --dataset_root /home/ssdArray/datasets/grasp_planning_datasets/graspnet\
                                "$1"\
                                --split test_seen