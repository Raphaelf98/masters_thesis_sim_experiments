#!/bin/bash

# Usage:
# ./run_declutter.sh <model>

MODEL=$1
SCENE=$2
NUM_OBJECTS=$3
if [ "$MODEL" = "GSNet" ]; then
    CKPT="/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar"
    CONFIG="."
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/GSNet/results"
    EXP_TAG="GSNet"
    NAME="."
elif [ "$MODEL" = "OriginalContactGraspNet" ]; then
    CKPT="/home/raphael/thesis/contact_graspnet/checkpoints/scene_test_2048_bs3_hor_sigma_001"
    CONFIG="config_original.yaml"
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/OriginalContactGraspNet/results"
    EXP_TAG="TFCGN"
    NAME="."
elif [ "$MODEL" = "ContactGraspNet" ]; then
    CKPT="/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-backup"
    CONFIG="config_original.yaml"
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/ContactGraspNet/results"
    EXP_TAG="CGN"
    NAME="."
elif [ "$MODEL" = "ContactGraspNetLoss" ]; then
    MODEL="ContactGraspNet"
    CKPT="/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-loss-final"
    CONFIG="config_original_surf_loss.yaml"
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/ContactGraspNetLoss/results"
    EXP_TAG="CGNL"
    NAME="."
elif [ "$MODEL" = "ContactFormer" ]; then
    CKPT="/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval"
    CONFIG="transformer_config.yaml"
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/ContactFormer/results"
    EXP_TAG="CF"
    NAME="ptv2"
elif [ "$MODEL" = "ContactFormerLoss" ]; then
    MODEL="ContactFormer"
    CKPT="/home/raphael/thesis/contact_former/checkpoints/ptv2-final"
    CONFIG="ptv2_final.yaml"
    RESULTS_DIR="/home/raphael/thesis_experiments/real_robot/ContactFormerLoss/results"
    EXP_TAG="CFL"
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
    --name "$NAME" \
    --scene "$SCENE" \
    --num_objects $NUM_OBJECTS