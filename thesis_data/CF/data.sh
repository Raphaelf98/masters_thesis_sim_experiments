#!/bin/bash

PROJECT="ContactGraspNet"
RUN_ID="robo-eval-backup_20250430172228"

OUT_PATH="/home/raphael/mount/plots/loss_plot.pdf"

python  thesis_data/collect_wb.py \
  --project "$PROJECT" \
  --run_id "$RUN_ID" \
  --out "$OUT_PATH" \
  -p