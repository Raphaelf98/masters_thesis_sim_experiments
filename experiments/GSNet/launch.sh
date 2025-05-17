#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model GSNet \
  --ckpt "/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar" \
  --config "." \
  --exp_tag GSNet \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/GSNet/results\
  --gpu 1\
  --num_runs 10