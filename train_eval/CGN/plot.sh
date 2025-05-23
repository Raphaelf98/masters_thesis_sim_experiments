#!/bin/bash

# Path to the experiment results directory
RESULTS_DIR_CF="/home/raphael/thesis/contact_former/checkpoints/ptv2-final/train_eval_results"
RESULTS_DIR_LOSS="/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval/train_eval_results"

RESULTS_DIR_CGN="/home/raphael/thesis/contact_former/checkpoints/ptv2-final/train_eval_results"
RESULTS_DIR_CGN_LOSS="/home/raphael/thesis/contact_former/checkpoints/robo-eval-backup/train_eval_results"


# Output path for the plot
OUTPUT_PDF="/home/raphael/mount/plots/summary_plot.pdf"

# Run the Python script
python get_te_stats.py --dir "$RESULTS_DIR_CF" --out "$OUTPUT_PDF"