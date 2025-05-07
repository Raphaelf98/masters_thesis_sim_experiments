#!/bin/bash

# Usage: ./run_experiments.sh <ModelName>
# ModelName must be one of: ContactFormer, ContactGraspNet, GSNet

if [ $# -ne 1 ]; then
    echo "Usage: $0 <ModelName>"
    echo "ModelName must be one of: ContactFormer, ContactGraspNet, GSNet"
    exit 1
fi

MODEL="$1"
ROOT_DIR="$(dirname "$(realpath "$0")")"
ENV=""

# Determine correct conda environment
case "$MODEL" in
    ContactFormer)
        ENV="contact_former"
        ;;
    ContactGraspNet)
        ENV="contact_former"
        ;;
    GSNet)
        ENV="graspness_cuda_env"
        ;;
    *)
        echo "Unknown model: $MODEL"
        exit 1
        ;;
esac

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate "$ENV" || { echo "Failed to activate conda env: $ENV"; exit 1; }

# List of experiment directories
EXPERIMENTS=("grasp_shake" "table_clear" "pick_drop")

for EXP in "${EXPERIMENTS[@]}"; do
    DIR="$ROOT_DIR/$EXP/$MODEL"
    SCRIPT="$DIR/${EXP}.sh"
    if [ -f "$SCRIPT" ]; then
        echo "Running $SCRIPT in environment $ENV..."
        bash "$SCRIPT"
    else
        echo "Script not found: $SCRIPT"
    fi
done
