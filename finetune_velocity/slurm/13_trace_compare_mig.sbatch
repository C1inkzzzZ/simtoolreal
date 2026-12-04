#!/bin/bash
# Diagnostic (README section 29.3): the released model on DexToolBench mallet_hammer swing_down, once through
# dextoolbench/eval_isaacgym.py unchanged (trace_dtb.py records it) and once through run_strike_eval.py with the same
# settings (plain task class, DexToolBench goals, 1 env, spacing 0.4, 2 zero-action steps first), then a step-by-step
# comparison of env 0 (obs, actions, goals, keypoint distance).
#   sbatch finetune_velocity/slurm/13_trace_compare_mig.sbatch
#SBATCH --job-name=trace_compare
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
CONFIG=${CONFIG:-pretrained_policy/config.yaml}
CKPT=${CKPT:-pretrained_policy/model.pth}
python finetune_velocity/force_eval/trace_dtb.py evals/trace/dtb.json --object_category hammer \
    --object_name mallet_hammer --task_name swing_down --config_path ${CONFIG} --checkpoint_path ${CKPT} \
    --output_dir evals/trace/dtb_out --num_episodes 1 --policy_name trace 2>&1 | grep -v "^Current value\|^Evaluating"
python finetune_velocity/force_eval/run_strike_eval.py --name trace_ours --out evals/trace --config ${CONFIG} \
    --checkpoint ${CKPT} --hammer mallet_hammer --fixture gauge --speed 0.3 --seconds 20 --plain-env --goals dtb \
    --envs 1 --zero-steps 2 --trace evals/trace/ours.json --extra task.env.envSpacing=0.4
echo "==================== comparison (A = dextoolbench/eval_isaacgym.py, B = run_strike_eval.py)"
python finetune_velocity/force_eval/compare_traces.py evals/trace/dtb.json evals/trace/ours.json
