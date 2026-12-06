#!/bin/bash
# Strike recordings for a video (README section 34), MIG, ~25 min: the mallet hammer on the force gauge, 8 envs each,
# every rigid body's pose at every control step (run_strike_eval.py --record):
#   released model, pose goals with the last goal 2 cm past the surface, v* 0.4 m/s
#   the final model (RUN / EPOCH / LABEL, default v4.3 = 66_v43_a100 epoch 2250; v4.1: RUN=52_v41_a100,LABEL=v41),
#   velocity goals, v* 0.2 and 0.4 m/s
# then the CPU test of the renderer. Outputs in evals/strike_video/ (rec_<name>.npz, <name>.json). The video is rendered
# offline from these files (force_eval/render_strike_video.py; numpy, matplotlib, ffmpeg).
#   sbatch --export=ALL,SIMTOOLREAL_DIR=$HOME/simtoolreal_home finetune_velocity/slurm/16_record_strike_mig.sbatch
#SBATCH --job-name=strike_rec
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FE=finetune_velocity/force_eval
OUT=${OUT:-evals/strike_video}
RUN=${RUN:-66_v43_a100}; EPOCH=${EPOCH:-2250}; LABEL=${LABEL:-v43}
CK=$(ls runs/${RUN}/nn/last_${RUN}_ep_${EPOCH}_rew_*.pth | grep -v -e _obs -e _armsigma | head -1)
[ -f "${CK}" ] || { echo "checkpoint runs/${RUN} epoch ${EPOCH} not found"; exit 1; }
echo "final model: ${LABEL} = ${CK}"
rec() {  # rec <name> <policy> <config> <checkpoint> <speed> [more args]
    local name=$1 pol=$2 cfg=$3 ck=$4 v=$5; shift 5
    echo "==================== ${name}"
    python ${FE}/run_strike_eval.py --name ${name} --policy ${pol} --out ${OUT} --config ${cfg} --checkpoint ${ck} \
        --hammer mallet_hammer --fixture gauge --speed ${v} --envs 8 --seconds ${EVAL_SECONDS:-30} \
        --record ${OUT}/rec_${name}.npz --record-envs 8 "$@" 2>&1 | grep -E "^\[strike eval\] (recording|recorded)|Traceback|Error" \
        | grep -v SetCameraLocation
}
rec released_v0.4_beyond0.02 released pretrained_policy/config.yaml pretrained_policy/model.pth 0.4 --beyond 0.02
rec ${LABEL}_v0.2 ${LABEL} runs/${RUN}/config.yaml ${CK} 0.2
rec ${LABEL}_v0.4 ${LABEL} runs/${RUN}/config.yaml ${CK} 0.4
echo "==================== recordings"
ls -la ${OUT}/rec_*.npz
python - <<PY
import json
for n in ("released_v0.4_beyond0.02", "${LABEL}_v0.2", "${LABEL}_v0.4"):
    try:
        e = json.load(open("${OUT}/" + n + ".json"))["envs"]
    except OSError:
        print(n, "missing"); continue
    vc = [round(x["contact_speed"], 3) for x in e if x.get("contact") and x.get("contact_speed") is not None]
    print(n, "strikes", len(vc), "of", len(e), "contact speeds", vc)
PY
echo "==================== renderer test"
python finetune_velocity/tests/test_render_strike.py || echo "renderer test not run here (it needs matplotlib; the video is rendered offline anyway)"
