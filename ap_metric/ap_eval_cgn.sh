#!/bin/bash

# Set the CUDA device
export CUDA_VISIBLE_DEVICES=0

# Activate the correct Python environment (optional, only if needed)
# source /home/raphael/miniconda3/bin/activate contact_former

# Run the evaluation script
python /home/raphael/thesis/thesis_experiments/ap_metric/ap_eval.py \
    --model ContactGraspNet \
    --ckpt /home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-loss \
    --dataset_root /home/ssdArray/datasets/grasp_planning_datasets/graspnet \
    --results_dir /home/raphael/thesis/thesis_experiments/ap_metric/dump_dir/ContactGraspNet \
    --split test_debug \
    --eval \
    --debug