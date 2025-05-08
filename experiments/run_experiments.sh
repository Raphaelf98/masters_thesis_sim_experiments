#!/bin/bash

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift ;;
        --ckpt) CKPT="$2"; shift ;;
        --config) CONFIG="$2"; shift ;;
        --exp_tag) TAG="$2"; shift ;;
        --results_dir) RESULTS="$2"; shift ;;
    esac
    shift
done

if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
    echo "Missing arguments!"
    exit 1
fi

ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# Define environment for each model
if [[ "$MODEL" == "ContactFormer" ]]; then
    ENV_NAME="contact_former"
elif [[ "$MODEL" == "ContactGraspNet" ]]; then
    ENV_NAME="contact_former"
elif [[ "$MODEL" == "GSNet" ]]; then
    ENV_NAME="graspness_cuda_env"
else
    echo "Unknown model: $MODEL"
    exit 1
fi

for TASK in grasp_shake table_clear pick_drop; do
    SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
    if [[ -f "$SCRIPT_PATH" ]]; then
        echo "Launching $TASK for $MODEL..."
        conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
            --model "$MODEL" \
            --ckpt "$CKPT" \
            --config "$CONFIG" \
            --results_dir "$RESULTS" \
            --exp_tag "$TAG"
    else
        echo "Missing Python script: $SCRIPT_PATH"
    fi
done
