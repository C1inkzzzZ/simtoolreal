#!/bin/bash
# v4.3 against its control run and v4.1 (devlog section 33), deterministic play on a MIG slice, ~1 h 20 min:
#   v4.3 (66_v43_a100) and the control (67_v43_control) at the same epoch EPOCH (default: the largest epoch both have
#   saved), and v4.1 (52_v41_a100 epoch 2250), each for PLAYMIN minutes (start-up included) at fixed level LEVEL on
#   v4.1's blocks (trajectory.yaml only: no speed changes; the exact velocity-window centre for all three), 384 envs;
#   then the play summaries. Run it once per level, e.g. both at once:
#   sbatch --export=ALL,LEVEL=1.0 finetune_velocity/archive/15_eval_v43_mig.sbatch
#   sbatch --export=ALL,LEVEL=0.0 finetune_velocity/archive/15_eval_v43_mig.sbatch
# Judged as in devlog 33: at level 1, v4.3's decelerating |dv| at least 0.02 m/s below the control's with the lost rate
# at most 0.03 above it; level 0 checks that neither lost the easy blocks (v4.1: track success 0.80, static 0.96).
#SBATCH --job-name=eval_v43
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:40:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LEVEL=${LEVEL:-1.0}
PLAYMIN=${PLAYMIN:-22}
A=66_v43_a100
C=67_v43_control
epochs() { ls runs/$1/nn/last_$1_ep_*_rew_*.pth 2>/dev/null | sed -E 's/.*_ep_([0-9]+)_rew_.*/\1/' | sort -n | uniq; }
if [ -z "${EPOCH}" ]; then
    EPOCH=$(comm -12 <(epochs $A | sort) <(epochs $C | sort) | sort -n | tail -1)
fi
ckpt() { ls runs/$1/nn/last_$1_ep_$2_rew_*.pth 2>/dev/null | grep -v -e _obs -e _armsigma | head -1; }
CA=$(ckpt $A ${EPOCH}); CC=$(ckpt $C ${EPOCH}); CB=$(ckpt 52_v41_a100 2250)
for f in "$CA" "$CC" "$CB"; do [ -f "$f" ] || { echo "checkpoint missing (epoch '${EPOCH}'): '$f'"; exit 1; }; done
echo "level ${LEVEL}, common epoch ${EPOCH}: ${CA} | ${CC} | ${CB}"

PLAYS=()
play() {  # play <label> <checkpoint>
    local out=logs/eval_v43_l${LEVEL}_$1_${SLURM_JOB_ID}.out
    echo "---- play $1: $2"
    timeout ${PLAYMIN}m python finetune_velocity/launch_from_pretrained.py --task timed --num-envs 384 \
        --name 68_eval_v43_$1 --checkpoint $2 --play --no-step-randomization \
        task.env.velocity.printEvery=400 task.env.trajectory.curriculum.fixedLevel=${LEVEL} \
        task.env.trajectory.timed.legacyVelCentre=false > ${out} 2>&1
    grep -E "Traceback|Error" ${out} | grep -v SetCameraLocation | head -5
    PLAYS+=("${out}")
}
play v43_ep${EPOCH} ${CA}
play control_ep${EPOCH} ${CC}
play v41_ep2250 ${CB}
echo "==================== summaries (level ${LEVEL}; order: v4.3, control, v4.1)"
python finetune_velocity/tools/summarize_play.py "${PLAYS[@]}"
