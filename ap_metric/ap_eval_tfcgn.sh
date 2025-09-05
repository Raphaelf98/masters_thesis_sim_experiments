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
conda run -n original_contact_graspnet_env python  /home/raphael/thesis/thesis_experiments/ap_metric/ap_eval.py \
    --model OriginalContactGraspNet \
    --dataset_root /home/ssdArray/datasets/grasp_planning_datasets/graspnet \
    --results_dir /home/raphael/thesis/thesis_experiments/ap_metric/dump_dir/OriginalContactGraspNet \
    --ckpt /home/raphael/thesis/contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_001 \
    --split test_seen \
    "$1"