#!/bin/bash
# Force-task evaluation, step 1 (README section 29): what Isaac Gym's contact-force readings mean. No robot, a few
# minutes on a MIG slice; runs the check at 2 substeps (as SimToolReal) and at 4.
#   sbatch finetune_velocity/slurm/9_force_validate_mig.sbatch
#SBATCH --job-name=force_val
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
python finetune_velocity/force_eval/validate_measurement.py --substeps 2
python finetune_velocity/force_eval/validate_measurement.py --substeps 4
python finetune_velocity/force_eval/validate_measurement.py --substeps 2 --contact-collection 1
