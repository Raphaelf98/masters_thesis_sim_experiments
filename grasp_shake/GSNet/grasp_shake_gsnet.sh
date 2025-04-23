
# conda run -n  graspness_cuda_env \
#     python /home/raphael/thesis/thesis_experiments/table_clear/table_clear.py \
#     --model "GSNet" \
#     --ckpt "/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar" \
#     --config ""


python /home/raphael/thesis/thesis_experiments/grasp_shake/grasp_shake_spc.py \
    --model "GSNet" \
    --ckpt "/home/raphael/thesis/graspness_implementation/log/log_kn/minkuresunet_epoch10.tar" \
    --config "." --results_dir "/home/raphael/thesis/thesis_experiments/grasp_shake/GSNet/results" --exp_tag "GSNet" 
