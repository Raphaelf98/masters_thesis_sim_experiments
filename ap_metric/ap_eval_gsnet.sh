#!/bin/bash

# Set the CUDA device
export CUDA_VISIBLE_DEVICES=0

# Activate the correct Python environment (optional, only if needed)
# source /home/raphael/miniconda3/bin/activate contact_former

# Run the evaluation script
python /home/raphael/thesis/thesis_experiments/ap_metric/ap_eval.py \
    --model OriginalContactGraspNet \
    --dataset_root /home/ssdArray/datasets/grasp_planning_datasets/graspnet \
    --results_dir /home/raphael/thesis/thesis_experiments/ap_metric/dump_dir/OriginalContactGraspNet \
    --ckpt /home/raphael/thesis/contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_001 \
    --split test_debug \
    --infer \
    --debug