#!/bin/bash
# Run a trajectory checkpoint WITHOUT training (MIG slice, ~20 min): deterministic actions by default, the curriculum
# frozen at LEVEL (default 0). The [trajectory] lines then show the policy's mean behaviour; training logs are
# collected with sampled (noisy) actions. Add MODE=--stochastic to sample actions as in training.
# NODR=1 turns off the official domain randomization that acts at every step (random object forces / torques, action
# and observation delays, object-pose delay and noise, joint-velocity noise); ARM=<x> sets the arm-speed multiplier.
#   sbatch --export=ALL,NAME=24_play_v3_det,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth \
#       finetune_velocity/slurm/8_play_traj_mig.sbatch
#SBATCH --job-name=traj_play
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
# 768 envs ran out of the 4.75 GB of a MIG slice after ~7 min in play mode (jobs 24319336 / 24319337): use 384
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DR=""
if [ -n "${NODR}" ]; then
  DR="task.env.forceScale=0.0 task.env.torqueScale=0.0 task.env.useActionDelay=False task.env.useObsDelay=False \
      task.env.useObjectStateDelayNoise=False task.env.jointVelocityObsNoiseStd=0.0"
fi
if [ -n "${ARM}" ]; then DR="${DR} task.env.trajectory.armSpeedMult=[${ARM},${ARM}]"; fi
echo "play overrides: ${DR} ${EXTRA}"
python finetune_velocity/launch_from_pretrained.py --task trajectory --num-envs ${ENVS:-384} --name ${NAME:-24_play} \
    --checkpoint ${CKPT:?set CKPT} --play ${MODE} \
    task.env.velocity.printEvery=400 task.env.trajectory.curriculum.fixedLevel=${LEVEL:-0.0} ${DR} ${EXTRA}
