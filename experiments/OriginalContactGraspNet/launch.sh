#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model OriginalContactGraspNet \
  --ckpt " " \
  --config " " \
  --exp_tag TFCGN \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/OriginalContactGraspNet/results \
  --gpu 1\
  --num_runs 10