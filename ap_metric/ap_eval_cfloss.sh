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
conda run -n contact_former python  /home/raphael/thesis/thesis_experiments/ap_metric/ap_eval.py \
    --model ContactFormer \
    --ckpt /home/raphael/thesis/contact_former/checkpoints/ptv2-final \
    --dataset_root /home/ssdArray/datasets/grasp_planning_datasets/graspnet \
    --results_dir /home/raphael/thesis/thesis_experiments/ap_metric/dump_dir/ContactFormerLoss \
    --config_file /home/raphael/thesis/contact_former/checkpoints/ptv2-final/ptv2_final.yaml \
    --split test_seen \
    "$1"
    