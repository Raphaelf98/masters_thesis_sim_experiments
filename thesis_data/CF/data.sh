#!/bin/bash

PROJECT="ContactGraspNet"
RUN_ID="robo-eval-backup_20250430172228"

OUT_PATH="/home/raphael/mount/plots/loss_plot.pdf"

python  thesis_data/plot_loss.py \
  --project "$PROJECT" \
  --out "$OUT_PATH" \
  --preview