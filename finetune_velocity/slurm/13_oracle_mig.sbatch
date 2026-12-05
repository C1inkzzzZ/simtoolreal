#!/bin/bash
# Actuation-limit test on a MIG slice (README section 32), one job (~1 h 15 min):
#   1. CPU tests of the scripted controller (finetune_velocity/tests/test_oracle.py; stop on failure);
#   2. deterministic play of v4.1 (epoch 2250) at fixed level 1 on v4.1's blocks, 384 envs, RUNMIN minutes
#      (start-up included), with the task SimToolRealTrajectoryTimedOracle: 17 groups of envs, group 0 the policy
#      unchanged, groups 1-16 the arm driven by the scripted controller (4 modes x 2 feed-forward leads x 2 gains)
#      while moving; the hand always the policy's;
#   3. the last [oracle] table: per group blocks, lost per block, |dv| accelerating / steady / decelerating, and how
#      often the arm actions sit at their limit while decelerating.
#   sbatch finetune_velocity/slurm/13_oracle_mig.sbatch
# Variables: BASE (checkpoint, default v4.1 epoch 2250), RUNMIN (55), ENVS (384), EXTRA (more overrides).
#SBATCH --job-name=oracle
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:20:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=${BASE:-$(ls runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_*.pth 2>/dev/null | grep -v -e _obs -e _armsigma | head -1)}
RUNMIN=${RUNMIN:-55}
[ -f "${BASE}" ] || { echo "checkpoint not found: '${BASE}'"; exit 1; }
echo "actuation-limit test: ${BASE}, ${ENVS:-384} envs, ${RUNMIN} min"

echo "==================== 1. CPU tests"
python finetune_velocity/tests/test_oracle.py || { echo "TESTS FAILED: not running"; exit 1; }

echo "==================== 2. play with the scripted arm (level 1, v4.1's blocks)"
OUT=logs/oracle_play_${SLURM_JOB_ID}.out
timeout ${RUNMIN}m python finetune_velocity/launch_from_pretrained.py --task timed --num-envs ${ENVS:-384} \
    --name 70_oracle_play --checkpoint ${BASE} --play --no-step-randomization \
    task.env.velocity.printEvery=400 task.env.trajectory.curriculum.fixedLevel=1.0 \
    task_name=SimToolRealTrajectoryTimedOracle task.name=SimToolRealTrajectoryTimedOracle ${EXTRA} > ${OUT} 2>&1
grep -E "Traceback|Error" ${OUT} | grep -v SetCameraLocation | head -10
grep -E "^\[oracle\] (jacobian|[0-9]+ groups)" ${OUT} | head -2

echo "==================== 3. last [oracle] table (cumulative; group 0 = v4.1's own arm, README 28: decel |dv| 0.139)"
N=$(grep -c "^\[oracle\] step" ${OUT})
echo "${N} tables in ${OUT}"
grep "^\[oracle\]" ${OUT} | grep -v -E "jacobian|groups over" | tail -19
