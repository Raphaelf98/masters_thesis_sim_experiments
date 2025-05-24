#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model ContactGraspNet \
  --ckpt "/home/raphael/thesis/contact_graspnet_pt/checkpoints/robo-eval-backup" \
  --config "config_original.yaml" \
  --exp_tag CGN \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/ContactGraspNet/results\
  --gpu 5\
  --num_runs 5\
  --experiments pick_drop\
  --seeds 2