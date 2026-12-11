#!/bin/bash
# Reference tracking at the easiest and the hardest curriculum level (Table VIII): deterministic play of V4 and V5
# on the training task with the curriculum frozen at level 0 and at level 1, 384 environments, per-step domain
# randomization off as in training. A play run has no end, so each one is stopped after MINUTES (default 20) and the
# [trajectory] statistics it printed are averaged (finetune_velocity/tools/summarize_play.py).
#
#   bash finetune_velocity/scripts/eval_tracking.sh             # V4 and V5 at levels 0 and 1 (4 x 20 min)
#   bash finetune_velocity/scripts/eval_tracking.sh v5          # only some policies
#   bash finetune_velocity/scripts/eval_tracking.sh --quick     # V5 at level 1 for 4 min: does it run?
#
# Logs: evals/tracking/play_<policy>_L<level>.out. The report's logs are in finetune_velocity/results/tracking.
set -uo pipefail
source "$(dirname "$0")/_policies.sh"
MINUTES=${MINUTES:-20}; LEVELS="0.0 1.0"; POLICIES=()
for a in "$@"; do if [ "$a" = "--quick" ]; then MINUTES=4; LEVELS="1.0"; else POLICIES+=("$a"); fi; done
if [ ${#POLICIES[@]} = 0 ]; then
    if [ "$LEVELS" = "1.0" ]; then POLICIES=(v5); else POLICIES=(v4 v5); fi
fi
mkdir -p evals/tracking
LOGS=()
for p in "${POLICIES[@]}"; do
    [[ "$p" =~ ^v[345]$ ]] || { echo "tracking play needs a time-indexed policy (v4, v5; v3 trains on another task)"; exit 1; }
    policy_files released  # the launcher builds the task from the released policy's config.yaml
    policy_files "$p"
    for L in ${LEVELS}; do
        log=evals/tracking/play_${p}_L${L}.out
        echo "==================== ${p} at level ${L}, ${MINUTES} min -> ${log}"
        timeout "${MINUTES}m" python finetune_velocity/launch_from_pretrained.py --task timed --num-envs 384 \
            --name "90_play_${p}_L${L}" --checkpoint "$CKPT" --play --no-step-randomization \
            task.env.velocity.printEvery=400 task.env.trajectory.curriculum.fixedLevel=${L} > "$log" 2>&1
        grep -E "Traceback|Error" "$log" | grep -v SetCameraLocation | head -5
        LOGS+=("$log")
    done
done
python finetune_velocity/tools/summarize_play.py "${LOGS[@]}"
