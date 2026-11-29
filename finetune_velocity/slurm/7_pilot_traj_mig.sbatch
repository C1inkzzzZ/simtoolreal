#!/bin/bash
# Pilot (MIG slice) before a full A100 trajectory run: 768 envs, 2000 epochs (~1 h), README section 20.
# It starts like the smoke test, so the first [trajectory] lines (critic warmup, actor frozen) measure the starting
# policy under the new diagnostics; the rest shows whether the velocity metrics move. Go / no-go criteria: README 20.
#   sbatch --export=ALL,NAME=18_traj31_pilot,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth \
#       finetune_velocity/slurm/7_pilot_traj_mig.sbatch
#SBATCH --job-name=traj_pilot
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# TASK: timed (default, time-indexed reference, README section 23) or trajectory (event-driven waypoints, v3)
source finetune_velocity/slurm/_common.sh
# NODR=1: official per-step randomization off; ARM=<x>: constant arm-speed multiplier (README section 22)
DR=""
if [ -n "${NODR}" ]; then DR="--no-step-randomization"; fi
if [ -n "${ARM}" ]; then DR="${DR} --arm-mult ${ARM}"; fi
python finetune_velocity/launch_from_pretrained.py --task ${TASK:-timed} --num-envs 768 --name ${NAME:-18_traj31_pilot} \
    --checkpoint ${CKPT:?set CKPT to the start checkpoint} --max-epochs ${EPOCHS:-2000} --save-every 250 ${DR} \
    task.env.velocity.printEvery=400 ${EXTRA}
