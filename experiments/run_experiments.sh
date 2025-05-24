# #!/bin/bash

# # Parse arguments
# while [[ "$#" -gt 0 ]]; do
#     case $1 in
#         --model) MODEL="$2"; shift ;;
#         --ckpt) CKPT="$2"; shift ;;
#         --config) CONFIG="$2"; shift ;;
#         --exp_tag) TAG="$2"; shift ;;
#         --results_dir) RESULTS="$2"; shift ;;
#     esac
#     shift
# done

# if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
#     echo "Missing arguments!"
#     exit 1
# fi

# ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# # Define environment for each model
# if [[ "$MODEL" == "ContactFormer" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "ContactGraspNet" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "GSNet" ]]; then
#     ENV_NAME="graspness_cuda_env"
# else
#     echo "Unknown model: $MODEL"
#     exit 1
# fi

# for TASK in grasp_shake table_clear pick_drop; do
#     SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
#     if [[ -f "$SCRIPT_PATH" ]]; then
#         echo "Launching $TASK for $MODEL..."
#         conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
#             --model "$MODEL" \
#             --ckpt "$CKPT" \
#             --config "$CONFIG" \
#             --results_dir "$RESULTS" \
#             --exp_tag "$TAG"
#     else
#         echo "Missing Python script: $SCRIPT_PATH"
#     fi
# done


# #!/bin/bash

# # Parse arguments
# while [[ "$#" -gt 0 ]]; do
#     case $1 in
#         --model) MODEL="$2"; shift ;;
#         --ckpt) CKPT="$2"; shift ;;
#         --config) CONFIG="$2"; shift ;;
#         --exp_tag) TAG="$2"; shift ;;
#         --results_dir) RESULTS="$2"; shift ;;
#         --gpu) GPU="$2"; shift ;;
#         *) echo "Unknown parameter passed: $1"; exit 1 ;;
#     esac
#     shift
# done

# # Check for required arguments
# if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
#     echo "Missing required arguments!"
#     echo "Usage: $0 --model MODEL --ckpt CKPT --config CONFIG --exp_tag TAG --results_dir DIR [--gpu GPU_ID]"
#     exit 1
# fi

# # Set default GPU if not provided
# if [[ -z "$GPU" ]]; then
#     GPU=0
# fi

# # Set environment variable for CUDA
# export CUDA_VISIBLE_DEVICES="$GPU"

# # Determine script root
# ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# # Select environment
# if [[ "$MODEL" == "ContactFormer" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "ContactGraspNet" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "OriginalContactGraspNet" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "GSNet" ]]; then
#     ENV_NAME="graspness_cuda_env"
# else
#     echo "Unknown model: $MODEL"
#     exit 1
# fi

# # Run all three experiment tasks
# for TASK in grasp_shake table_clear pick_drop; do
#     SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
#     if [[ -f "$SCRIPT_PATH" ]]; then
#         echo "Launching $TASK for $MODEL on GPU $GPU..."
#         conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
#             --model "$MODEL" \
#             --ckpt "$CKPT" \
#             --config "$CONFIG" \
#             --results_dir "$RESULTS" \
#             --exp_tag "$TAG"
#     else
#         echo "Missing Python script: $SCRIPT_PATH"
#     fi
# done
#!/bin/bash

# Parse arguments
# while [[ "$#" -gt 0 ]]; do
#     case $1 in
#         --model) MODEL="$2"; shift ;;
#         --ckpt) CKPT="$2"; shift ;;
#         --config) CONFIG="$2"; shift ;;
#         --exp_tag) TAG="$2"; shift ;;
#         --results_dir) RESULTS="$2"; shift ;;
#         --gpu) GPU="$2"; shift ;;
#         --num_runs) NUM_RUNS="$2"; shift ;;
#         *) echo "Unknown parameter passed: $1"; exit 1 ;;
#     esac
#     shift
# done

# # Check for required arguments
# if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
#     echo "Missing required arguments!"
#     echo "Usage: $0 --model MODEL --ckpt CKPT --config CONFIG --exp_tag TAG --results_dir DIR [--gpu GPU_ID] [--num_runs N]"
#     exit 1
# fi

# # Set defaults
# GPU=${GPU:-0}
# NUM_RUNS=${NUM_RUNS:-1}

# # Set environment variable for CUDA
# export CUDA_VISIBLE_DEVICES="$GPU"

# # Determine script root
# ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# # Select environment
# if [[ "$MODEL" == "ContactFormer" || "$MODEL" == "ContactGraspNet" || "$MODEL" == "OriginalContactGraspNet" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "GSNet" ]]; then
#     ENV_NAME="graspness_cuda_env"
# else
#     echo "Unknown model: $MODEL"
#     exit 1
# fi

# # Run experiment tasks multiple times with different seeds
# for (( RUN=0; RUN<NUM_RUNS; RUN++ ))
# do
#     SEED=$RUN
#     echo "==== Starting Run $RUN with SEED=$SEED ===="

#     for TASK in grasp_shake table_clear pick_drop; do
#         SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
#         if [[ -f "$SCRIPT_PATH" ]]; then
#             echo "Launching $TASK for $MODEL on GPU $GPU with SEED=$SEED..."
#             conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
#                 --model "$MODEL" \
#                 --ckpt "$CKPT" \
#                 --config "$CONFIG" \
#                 --results_dir "$RESULTS" \
#                 --exp_tag "${TAG}_run$RUN" \
#                 --seed "$SEED"
#         else
#             echo "Missing Python script: $SCRIPT_PATH"
#         fi
#     done
# done
# #!/bin/bash

# # Parse arguments
# EXPERIMENTS=()
# while [[ "$#" -gt 0 ]]; do
#     case $1 in
#         --model) MODEL="$2"; shift ;;
#         --ckpt) CKPT="$2"; shift ;;
#         --config) CONFIG="$2"; shift ;;
#         --exp_tag) TAG="$2"; shift ;;
#         --results_dir) RESULTS="$2"; shift ;;
#         --gpu) GPU="$2"; shift ;;
#         --num_runs) NUM_RUNS="$2"; shift ;;
#         --experiments)
#             shift
#             while [[ "$#" -gt 0 && "$1" != --* ]]; do
#                 EXPERIMENTS+=("$1")
#                 shift
#             done
#             continue
#             ;;
#         *) echo "Unknown parameter passed: $1"; exit 1 ;;
#     esac
#     shift
# done

# # Check for required arguments
# if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
#     echo "Missing required arguments!"
#     echo "Usage: $0 --model MODEL --ckpt CKPT --config CONFIG --exp_tag TAG --results_dir DIR --experiments EXP1 [EXP2 ...] [--gpu GPU_ID] [--num_runs N]"
#     exit 1
# fi

# # Set defaults
# GPU=${GPU:-0}
# NUM_RUNS=${NUM_RUNS:-1}

# # Set environment variable for CUDA
# export CUDA_VISIBLE_DEVICES="$GPU"

# # Determine script root
# ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# # Select environment
# if [[ "$MODEL" == "ContactFormer" || "$MODEL" == "ContactGraspNet" || "$MODEL" == "OriginalContactGraspNet" ]]; then
#     ENV_NAME="contact_former"
# elif [[ "$MODEL" == "GSNet" ]]; then
#     ENV_NAME="graspness_cuda_env"
# else
#     echo "Unknown model: $MODEL"
#     exit 1
# fi

# # Run experiment tasks
# for (( RUN=0; RUN<NUM_RUNS; RUN++ ))
# do
#     SEED=$RUN
#     echo "==== Starting Run $RUN with SEED=$SEED ===="

#     for TASK in "${EXPERIMENTS[@]}"; do
#         SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
#         if [[ -f "$SCRIPT_PATH" ]]; then
#             echo "Launching $TASK for $MODEL on GPU $GPU with SEED=$SEED..."
#             conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
#                 --model "$MODEL" \
#                 --ckpt "$CKPT" \
#                 --config "$CONFIG" \
#                 --results_dir "$RESULTS" \
#                 --exp_tag "${TAG}_run$RUN" \
#                 --seed "$SEED"
#         else
#             echo "Missing Python script: $SCRIPT_PATH"
#         fi
#     done
# done
#!/bin/bash

# Parse arguments
EXPERIMENTS=()
SEEDS=()
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift ;;
        --ckpt) CKPT="$2"; shift ;;
        --config) CONFIG="$2"; shift ;;
        --exp_tag) TAG="$2"; shift ;;
        --results_dir) RESULTS="$2"; shift ;;
        --gpu) GPU="$2"; shift ;;
        --num_runs) NUM_RUNS="$2"; shift ;;
        --experiments)
            shift
            while [[ "$#" -gt 0 && "$1" != --* ]]; do
                EXPERIMENTS+=("$1")
                shift
            done
            continue
            ;;
        --seeds)
            shift
            while [[ "$#" -gt 0 && "$1" != --* ]]; do
                SEEDS+=("$1")
                shift
            done
            continue
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Check for required arguments
if [[ -z "$MODEL" || -z "$CKPT" || -z "$CONFIG" || -z "$TAG" || -z "$RESULTS" ]]; then
    echo "Missing required arguments!"
    echo "Usage: $0 --model MODEL --ckpt CKPT --config CONFIG --exp_tag TAG --results_dir DIR --experiments EXP1 [EXP2 ...] [--gpu GPU_ID] [--num_runs N] [--seeds S1 S2 ...]"
    exit 1
fi

# Set defaults
GPU=${GPU:-0}
NUM_RUNS=${NUM_RUNS:-1}

# Set default seeds if none provided
if [[ ${#SEEDS[@]} -eq 0 ]]; then
    for ((i=0; i<NUM_RUNS; i++)); do
        SEEDS+=("$i")
    done
fi

# Set environment variable for CUDA
export CUDA_VISIBLE_DEVICES="$GPU"

# Determine script root
ROOT_DIR=$(dirname "$(dirname "$(realpath "$0")")")

# Select environment
if [[ "$MODEL" == "ContactFormer" || "$MODEL" == "ContactGraspNet" || "$MODEL" == "OriginalContactGraspNet" ]]; then
    ENV_NAME="contact_former"
elif [[ "$MODEL" == "GSNet" ]]; then
    ENV_NAME="graspness_cuda_env"
else
    echo "Unknown model: $MODEL"
    exit 1
fi

# Run experiment tasks with specified or default seeds
for SEED in "${SEEDS[@]}"; do
    echo "==== Starting Run with SEED=$SEED ===="

    for TASK in "${EXPERIMENTS[@]}"; do
        SCRIPT_PATH="$ROOT_DIR/$TASK/${TASK}.py"
        if [[ -f "$SCRIPT_PATH" ]]; then
            echo "python $SCRIPT_PATH --model $MODEL --ckpt $CKPT --config $CONFIG --results_dir $RESULTS --exp_tag ${TAG}_seed${SEED} --seed $SEED"

            conda run -n "$ENV_NAME" python "$SCRIPT_PATH" \
                 --model "$MODEL" \
                 --ckpt "$CKPT" \
                 --config "$CONFIG" \
                 --results_dir "$RESULTS" \
                 --exp_tag "${TAG}_seed${SEED}" \
                 --seed "$SEED"
        else
            echo "Missing Python script: $SCRIPT_PATH"
        fi
    done
done
