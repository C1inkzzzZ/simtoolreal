#!/bin/bash
# v4.3 smoke test on a MIG slice (devlog section 33): does the code run, before the A100 runs. ~40 min:
#   1. the CPU tests (stop on failure);
#   2. 200 epochs from v4.1 (epoch 2250) with trajectory_v43.yaml (768 envs, NODR, bounds fix), saving at 100 / 200;
#   3. checks: the settings the task printed, errors, the first and last [trajectory] lines (narrow q at the end of
#      each), NaN in the tracking reward, and the saved checkpoints.
# It does not judge learning (200 MIG epochs are ~6 A100 epochs of data).
#   sbatch finetune_velocity/archive/14_smoke_v43_mig.sbatch
# Variables: NAME (65_v43_smoke), TRAJCFG (finetune_velocity/archive/trajectory_v43.yaml), EPOCHS (200), BASE.
#SBATCH --job-name=v43_smoke
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
NAME=${NAME:-65_v43_smoke}
TRAJCFG=${TRAJCFG:-finetune_velocity/archive/trajectory_v43.yaml}
BASE=${BASE:-$(ls runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_*.pth 2>/dev/null | grep -v -e _obs -e _armsigma | head -1)}
[ -f "${BASE}" ] || { echo "start checkpoint not found: '${BASE}'"; exit 1; }
[ -f "${TRAJCFG}" ] || { echo "missing ${TRAJCFG}"; exit 1; }
echo "v4.3 smoke ${NAME}: start ${BASE}, ${TRAJCFG}, ${EPOCHS:-200} epochs"

echo "==================== 1. CPU tests"
python finetune_velocity/tests/test_trajectories.py || { echo "TESTS FAILED: not training"; exit 1; }

echo "==================== 2. training"
OUT=logs/${NAME}_train_${SLURM_JOB_ID}.out
python finetune_velocity/launch_from_pretrained.py --task timed --num-envs 768 --name ${NAME} --checkpoint ${BASE} \
    --max-epochs ${EPOCHS:-200} --save-every 100 --no-step-randomization --trajectory-config ${TRAJCFG} \
    task.env.velocity.printEvery=400 train.params.config.bounds_loss_coef=0.01 ${EXTRA} > ${OUT} 2>&1
echo "exit code $?"

echo "==================== 3. checks (${OUT})"
grep -E "Traceback|Error" ${OUT} | grep -v SetCameraLocation | head -10
grep -E "^\[trajectory\] TIME-INDEXED|merged .* over trajectory.yaml" ${OUT} | head -3
grep -A16 "^timed:" ${OUT} | head -17
N=$(grep -c "^\[trajectory\] step" ${OUT})
echo "${N} [trajectory] lines; first and last:"
grep "^\[trajectory\] step" ${OUT} | head -1
grep "^\[trajectory\] step" ${OUT} | tail -1
echo "lines with NaN tracking reward: $(grep '^\[trajectory\] step' ${OUT} | grep -c 'track rew/step nan')"
echo "lines without the narrow-kernel field: $(grep '^\[trajectory\] step' ${OUT} | grep -vc 'narrow q_pos')"
ls -la runs/${NAME}/nn/ 2>/dev/null | grep -E "ep_(100|200)" || echo "NO CHECKPOINTS SAVED"
