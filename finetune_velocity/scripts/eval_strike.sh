#!/bin/bash
# Strike evaluation of the report (Table VI, Fig. 7): the hammer strikes the force gauge at a commanded impact speed
# v* = 0.2 / 0.3 / 0.4 m/s, 32 environments per setting; contact speed, momentum at contact, speed-accurate strikes.
#
#   bash finetune_velocity/scripts/eval_strike.sh                 # released, released +2 cm, V4, V5 (~2 h on one GPU)
#   bash finetune_velocity/scripts/eval_strike.sh v5              # only some policies
#   bash finetune_velocity/scripts/eval_strike.sh --quick         # V5, mallet, v* = 0.3, 4 envs (~5 min): does it run?
#
# The released policy gets the strike as pose goals (and once more with the last goal 2 cm past the surface); V4 / V5
# get it as a time-indexed reference with velocities (finetune_velocity/force_eval/run_strike_eval.py). Results:
# evals/strike_eval/<policy>_<hammer>_gauge_v<speed>.json and the tables in evals/strike_eval/summary.md; the numbers
# of the report are in finetune_velocity/results/strike_eval (there V5 is still called v41, its run name).
set -euo pipefail
source "$(dirname "$0")/_policies.sh"
QUICK=0; POLICIES=()
for a in "$@"; do if [ "$a" = "--quick" ]; then QUICK=1; else POLICIES+=("$a"); fi; done
if [ $QUICK = 1 ]; then
    OUT=${OUT:-evals/strike_quick}; SPEEDS="0.3"; ENVS=4; HAMMERS="mallet_hammer"; [ ${#POLICIES[@]} = 0 ] && POLICIES=(v5)
else
    OUT=${OUT:-evals/strike_eval}; SPEEDS="0.2 0.3 0.4"; ENVS=32; HAMMERS="mallet_hammer claw_hammer"
    [ ${#POLICIES[@]} = 0 ] && POLICIES=(released v4 v5)
fi
run() {  # run <policy> <name> <args...>
    local p=$1 name=$2; shift 2
    echo "==================== ${name}"
    python finetune_velocity/force_eval/run_strike_eval.py --name "${name}" --policy "${p}" --out "${OUT}" \
        --config "${CONFIG}" --checkpoint "${CKPT}" --envs ${ENVS} --seconds 30 --fixture gauge "$@" \
        || echo "FAILED: ${name}"
}
for p in "${POLICIES[@]}"; do
    policy_files "$p"
    for V in ${SPEEDS}; do
        for H in ${HAMMERS}; do run "$p" "${p}_${H}_gauge_v${V}" --hammer "$H" --speed "$V"; done
        if [ "$p" = released ] && [ $QUICK = 0 ]; then
            run "$p" "${p}_mallet_hammer_gauge_v${V}_beyond0.02" --hammer mallet_hammer --speed "$V" --beyond 0.02
        fi
    done
done
python finetune_velocity/force_eval/summarize_strike_eval.py "${OUT}"
