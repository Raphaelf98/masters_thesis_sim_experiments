#!/bin/bash

# Usage:
# ./run_declutter.sh <model>

MODEL=$1

if [ "$MODEL" = "GSNet" ]; then
    CKPT="/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar"
    CONFIG="."
    RESULTS_DIR="/home/raphael/thesis/thesis_experiments/real_robot/GSNet/results"
    EXP_TAG="GSNet"
    NAME="."
elif [ "$MODEL" = "ContactGraspNet" ]; then
    CKPT="/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval"
    CONFIG="config_original.yaml"
    RESULTS_DIR="/home/raphael/thesis/thesis_experiments/real_robot/ContactGraspNet/results"
    EXP_TAG="CGN"
    NAME="."
elif [ "$MODEL" = "ContactFormer" ]; then
    CKPT="/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval"
    CONFIG="transformer_config.yaml"
    RESULTS_DIR="/home/raphael/thesis/thesis_experiments/real_robot/ContactGraspNet/results"
    EXP_TAG="CF"
    NAME="ptv2"
else
    echo "Unsupported model: $MODEL"
    exit 1
fi

python3 /home/raphael/thesis_experiments/real_robot/declutter.py \
    --model "$MODEL" \
    --ckpt "$CKPT" \
    --config "$CONFIG" \
    --results_dir "$RESULTS_DIR" \
    --exp_tag "$EXP_TAG" \
    --name "$NAME"