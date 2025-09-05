#!/bin/bash
# Check for valid input
if [[ "$1" != "--infer" && "$1" != "--eval" ]]; then
  echo "Usage: $0 [--infer | --eval]"
  exit 1
fi
export CUDA_VISIBLE_DEVICES=1

# Get the directory of the current script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Call ap_eval.sh with the passed argument
# "$SCRIPT_DIR/ap_eval_cf.sh" "$1"
# "$SCRIPT_DIR/ap_eval_cfloss.sh" "$1"
# "$SCRIPT_DIR/ap_eval_cgn.sh" "$1"
"$SCRIPT_DIR/ap_eval_gsnet.sh" "$1"
"$SCRIPT_DIR/ap_eval_tfcgn.sh" "$1"
"$SCRIPT_DIR/ap_eval_cgnloss.sh" "$1"%