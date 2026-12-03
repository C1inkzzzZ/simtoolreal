#!/bin/bash
# Force-task evaluation, step 2 (README section 29): strike geometry with the real hammers, no robot (a few minutes).
#   sbatch finetune_velocity/slurm/10_strike_replay_mig.sbatch
#SBATCH --job-name=strike_replay
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
python finetune_velocity/force_eval/replay_strike.py
