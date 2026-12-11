#!/bin/bash
# v4.2 pilot on a MIG slice (devlog section 31), everything in one job:
#   1. the CPU tests of the trajectory sampler (stop on failure);
#   2. training from v4.1 (epoch 2250) with trajectory_v42.yaml and the arm exploration std lowered to ARMSIGMA,
#      768 envs, EPOCHS epochs (the first 20: critic only, so the first [trajectory] lines are v4.1 on v4.2's blocks);
#   3. deterministic play at fixed level 1 (384 envs, PLAYMIN minutes each, start-up included) of the pilot's last
#      checkpoint and of v4.1, on v4.1's blocks (no speed changes: the comparison of devlog section 28) and on v4.2's;
#   4. the play summaries (finetune_velocity/tools/summarize_play.py).
#   sbatch --export=ALL,NAME=60_v42_pilot finetune_velocity/archive/12_pilot_v42_mig.sbatch
# Variables: NAME (run name), BASE (start checkpoint, default v4.1 epoch 2250), EPOCHS (2000), ARMSIGMA (0.5; none:
# the checkpoint's own), TRAJCFG (finetune_velocity/archive/trajectory_v42.yaml), EXTRA (more overrides for training only;
# play always uses TRAJCFG as it is), PLAYMIN (22), SKIPBASE=1 (skip the two v4.1 plays, e.g. in the ablations).
# Ablations of devlog 31.1 (one change left out each; v4.1's plays are in job 24415746):
#   sbatch --export=ALL,NAME=61_v42_keepsigma,ARMSIGMA=none,SKIPBASE=1 finetune_velocity/archive/12_pilot_v42_mig.sbatch
#   sbatch --export=ALL,NAME=62_v42_noweight,EXTRA=task.env.trajectory.timed.phaseWeight=1.0,SKIPBASE=1 ...
#   sbatch --export=ALL,NAME=63_v42_nochanges,EXTRA=task.env.trajectory.speedChangeProb=0.0,SKIPBASE=1 ...
#SBATCH --job-name=v42_pilot
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:30:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
NAME=${NAME:-60_v42_pilot}
BASE=${BASE:-$(ls runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_*.pth 2>/dev/null | grep -v -e _obs -e _armsigma | head -1)}
TRAJCFG=${TRAJCFG:-finetune_velocity/archive/trajectory_v42.yaml}
ARMSIGMA=${ARMSIGMA:-0.5}
[ "${ARMSIGMA}" = "none" ] && ARMSIGMA=""
PLAYMIN=${PLAYMIN:-22}
[ -f "${BASE}" ] || { echo "start checkpoint not found: '${BASE}'"; exit 1; }
[ -f "${TRAJCFG}" ] || { echo "missing ${TRAJCFG}"; exit 1; }
echo "v4.2 pilot ${NAME}: start ${BASE}, ${TRAJCFG}, arm sigma ${ARMSIGMA:-unchanged}, ${EPOCHS:-2000} epochs"

echo "==================== 1. CPU tests"
python finetune_velocity/tests/test_trajectories.py || { echo "TESTS FAILED: not training"; exit 1; }

echo "==================== 2. training"
python finetune_velocity/launch_from_pretrained.py --task timed --num-envs 768 --name ${NAME} --checkpoint ${BASE} \
    --max-epochs ${EPOCHS:-2000} --save-every 250 --no-step-randomization --trajectory-config ${TRAJCFG} \
    ${ARMSIGMA:+--arm-sigma ${ARMSIGMA}} task.env.velocity.printEvery=400 \
    train.params.config.bounds_loss_coef=0.01 ${EXTRA}
LAST=$(ls -t runs/${NAME}/nn/last_${NAME}_ep_*.pth 2>/dev/null | head -1)
[ -f "${LAST}" ] || { echo "no checkpoint in runs/${NAME}/nn: training failed"; exit 1; }
echo "last checkpoint: ${LAST}"

echo "==================== 3. deterministic play at level 1 (${PLAYMIN} min each)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PLAYS=()
play() {  # play <label> <checkpoint> [launch options]
    local label=$1 ckpt=$2; shift 2
    local out=logs/${NAME}_play_${label}_${SLURM_JOB_ID}.out
    echo "---- play ${label}: ${ckpt} $*"
    timeout ${PLAYMIN}m python finetune_velocity/launch_from_pretrained.py --task timed --num-envs 384 \
        --name ${NAME}_play_${label} --checkpoint ${ckpt} --play --no-step-randomization "$@" \
        task.env.velocity.printEvery=400 task.env.trajectory.curriculum.fixedLevel=1.0 > ${out} 2>&1
    grep -E "Traceback|Error" ${out} | grep -v SetCameraLocation | head -5
    PLAYS+=("${out}")
}
play v42_on_v41blocks ${LAST}
if [ -z "${SKIPBASE}" ]; then play v41_on_v41blocks ${BASE}; fi
play v42_on_v42blocks ${LAST} --trajectory-config ${TRAJCFG}
if [ -z "${SKIPBASE}" ]; then play v41_on_v42blocks ${BASE} --trajectory-config ${TRAJCFG}; fi

echo "==================== 4. play summaries (v4.1, job 24415746: decel |dv| 0.139 on v4.1's blocks, lost 0.283 on v4.2's)"
python finetune_velocity/tools/summarize_play.py "${PLAYS[@]}"
