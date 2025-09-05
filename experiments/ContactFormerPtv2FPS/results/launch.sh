#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../run_experiments.sh" \
  --model ContactFormer \
  --ckpt /home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval-fps \
  --config transformer_config_fps.yaml \
  --exp_tag CFPFS \
  --results_dir /home/raphael/thesis/thesis_experiments/experiments/ContactFormerPtv2FPS/results\
  --gpu 1\
  --num_runs 5\
  --experiments pick_drop grasp_shake table_clear \
  --seeds 0 1 2 3 4 \