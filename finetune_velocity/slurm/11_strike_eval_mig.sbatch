#!/bin/bash
# Force-task evaluation, step 3 (README section 29): one policy strikes the gauge or the nail, one run per speed.
#   sbatch --export=ALL,NAME=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth \
#       finetune_velocity/slurm/11_strike_eval_mig.sbatch
# HAMMER (mallet_hammer), FIXTURE (gauge | nail), SPEEDS ("0.2 0.3 0.4"), ENVS (64), BEYOND (pose policies, 0),
# EXTRA="key=value ...": more config overrides; AWAY=1: diagnostic, the fixture far below the floor; HOLD (nail, 2), EVAL_SECONDS (20; not SECONDS, which bash sets itself). Results: evals/strike/<NAME>_<HAMMER>_<FIXTURE>_v<speed>[_beyond<b>].json
#SBATCH --job-name=strike_eval
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HAMMER=${HAMMER:-mallet_hammer}
FIXTURE=${FIXTURE:-gauge}
BEYOND=${BEYOND:-0}
SUFFIX=""
if [ "${BEYOND}" != "0" ]; then SUFFIX="_beyond${BEYOND}"; fi
AWAYFLAG=""
if [ -n "${AWAY}" ]; then AWAYFLAG="--fixture-away"; SUFFIX="${SUFFIX}_away"; fi
for V in ${SPEEDS:-0.2 0.3 0.4}; do
    python finetune_velocity/force_eval/run_strike_eval.py --name ${NAME}_${HAMMER}_${FIXTURE}_v${V}${SUFFIX} \
        --config ${CONFIG} --checkpoint ${CKPT} --hammer ${HAMMER} --fixture ${FIXTURE} --speed ${V} \
        --envs ${ENVS:-64} --beyond ${BEYOND} --hold ${HOLD:-2} --seconds ${EVAL_SECONDS:-20} ${AWAYFLAG} --extra ${EXTRA}
done
