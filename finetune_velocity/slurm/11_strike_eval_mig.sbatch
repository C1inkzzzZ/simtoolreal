#!/bin/bash
# Force-task evaluation (README section 29.3): one policy, every strike run, on a MIG slice (~45-60 min).
#   mallet hammer on the force gauge and on the nail (hold 20 N), claw hammer on the gauge, at v* 0.2 / 0.3 / 0.4 m/s,
#   32 envs each; BEYOND=0.02 adds the pose-goal variant with the last goal 2 cm past the surface (released model);
#   CHECK=1 first runs DexToolBench's own evaluation and this runner on DexToolBench's mallet swing_down goals (same
#   policy, same environment) and compares them step by step: the two must agree before the strike numbers count.
#   sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02,CHECK=1 \
#       finetune_velocity/slurm/11_strike_eval_mig.sbatch
#   sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
# RUN + EPOCH: CONFIG=runs/<RUN>/config.yaml and the checkpoint runs/<RUN>/nn/last_<RUN>_ep_<EPOCH>_*.pth.
# Results: evals/strike_eval3/<POLICY>_<hammer>_<fixture>_v<speed>[_beyond<b>].json; the summary of all runs so far at
# the end of the log (python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval3).
#SBATCH --job-name=strike_eval
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FE=finetune_velocity/force_eval
OUT=${OUT:-evals/strike_eval3}  # evals/strike_eval, evals/strike_eval2: the runs of 29.4, 29.5
if [ -n "${RUN}" ]; then
    CONFIG=${CONFIG:-runs/${RUN}/config.yaml}
    matches=( runs/${RUN}/nn/last_${RUN}_ep_${EPOCH:?set EPOCH with RUN}_*.pth )
    if [ ${#matches[@]} -ne 1 ] || [ ! -f "${matches[0]}" ]; then
        echo "checkpoint runs/${RUN}/nn/last_${RUN}_ep_${EPOCH}_*.pth: ${#matches[@]} matches: ${matches[*]}"; exit 1
    fi
    CKPT=${matches[0]}
fi
for f in "${CONFIG:?set CONFIG or RUN}" "${CKPT:?set CKPT or RUN + EPOCH}"; do
    [ -f "$f" ] || { echo "missing file: $f"; exit 1; }
done
echo "strike evaluation: policy ${POLICY:?set POLICY}, config ${CONFIG}, checkpoint ${CKPT}, output ${OUT}"

if [ -n "${CHECK}" ]; then
    echo "==================== check: DexToolBench's evaluation vs this runner, mallet_hammer swing_down"
    python ${FE}/trace_dtb.py evals/strike_check/dtb_trace.json --object_category hammer --object_name mallet_hammer \
        --task_name swing_down --config_path ${CONFIG} --checkpoint_path ${CKPT} --output_dir evals/strike_check/dtb_out \
        --num_episodes 1 --policy_name check 2>&1 | grep -E "Done:|trace_dtb|Traceback|Error"
    python ${FE}/run_strike_eval.py --name check_runner --policy ${POLICY} --out evals/strike_check --config ${CONFIG} \
        --checkpoint ${CKPT} --hammer mallet_hammer --plain-env --goals dtb --envs 1 --seconds 20 \
        --trace evals/strike_check/runner_trace.json 2>&1 | grep -E -A2 "^== |Traceback|Error"
    python ${FE}/compare_traces.py evals/strike_check/dtb_trace.json evals/strike_check/runner_trace.json
fi

run() {
    local name=$1; shift
    echo "==================== ${POLICY}_${name}"
    python ${FE}/run_strike_eval.py --name ${POLICY}_${name} --policy ${POLICY} --out ${OUT} --config ${CONFIG} \
        --checkpoint ${CKPT} --envs ${ENVS:-32} --seconds ${EVAL_SECONDS:-30} "$@" ${EXTRA:+--extra ${EXTRA}} \
        || echo "FAILED: ${POLICY}_${name}"
}
for V in ${SPEEDS:-0.2 0.3 0.4}; do
    run mallet_hammer_gauge_v${V} --hammer mallet_hammer --fixture gauge --speed ${V}
    run mallet_hammer_nail_v${V} --hammer mallet_hammer --fixture nail --hold ${HOLD:-20} --speed ${V}
    run claw_hammer_gauge_v${V} --hammer claw_hammer --fixture gauge --speed ${V}
    if [ -n "${BEYOND}" ]; then
        run mallet_hammer_gauge_v${V}_beyond${BEYOND} --hammer mallet_hammer --fixture gauge --speed ${V} --beyond ${BEYOND}
        run mallet_hammer_nail_v${V}_beyond${BEYOND} --hammer mallet_hammer --fixture nail --hold ${HOLD:-20} \
            --speed ${V} --beyond ${BEYOND}
    fi
done
echo "==================== summary of all runs in ${OUT} so far"
python ${FE}/summarize_strike_eval.py ${OUT}
