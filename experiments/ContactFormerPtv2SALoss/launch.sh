#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model ContactFormer \
  --ckpt /home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval-loss \
  --config transformer_config_surface_loss.yaml \
  --exp_tag CFSALOSS \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/ContactFormerPtv2SALoss/results\
  --gpu 1\
  --num_runs 10