#!/bin/bash
# Force-task evaluation, checks for README section 29.4 (no robot, a few minutes): does the gauge's impact / push split
# recover the impact when a push is added after contact, and which nail hold forces a strike at 0.2-0.4 m/s can drive.
#   sbatch finetune_velocity/slurm/12_force_split_mig.sbatch
#SBATCH --job-name=force_split
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
cd finetune_velocity/force_eval && python validate_split.py
