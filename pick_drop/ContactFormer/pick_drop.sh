
export CUDA_VISIBLE_DEVICES=5

python /home/raphael/thesis/thesis_experiments/pick_drop/pick_drop.py \
    --model "ContactFormer" \
    --ckpt "/home/raphael/thesis/contact_former/checkpoints/ptv2-revised-robo-eval" \
    --config "transformer_config.yaml" --results_dir "/home/raphael/thesis/thesis_experiments/pick_drop/ContactFormer/results" --exp_tag "CF" --seed 16
