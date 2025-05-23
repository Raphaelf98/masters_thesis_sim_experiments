#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model ContactFormer \
  --ckpt /home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval \
  --config transformer_config.yaml \
  --exp_tag CFSA \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/ContactFormerPtv2SA/results\
  --gpu 6\
  --num_runs 10 