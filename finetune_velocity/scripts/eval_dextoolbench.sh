#!/bin/bash
# DexToolBench (Table VII): 24 tool-task pairs x 10 episodes with SimToolReal's own goal trajectories (static pose
# goals only), success = share of the trajectory's goals reached. The goal trajectories and tool meshes are in the
# repository (dextoolbench/trajectories, assets/urdf/dextoolbench); no extra download is needed.
#
#   bash finetune_velocity/scripts/eval_dextoolbench.sh                    # V5 (~1-2 h on one GPU)
#   bash finetune_velocity/scripts/eval_dextoolbench.sh released v2 v4 v5  # every column of Table VII
#   bash finetune_velocity/scripts/eval_dextoolbench.sh --quick            # V5, 1 episode per pair: does it run?
#
# Each policy runs at the arm speed it was trained with: the released policy unchanged; V2 at the velocity
# curriculum's final level (0.10); V4 / V5 with the trajectory curriculum frozen at 1.0 (their arm speed is the same
# at every level). Results: evals/ft_<policy>/summary.txt; the report's are in finetune_velocity/results/dextoolbench
# (ft_pretrained = released, ft_v41 = V5).
set -euo pipefail
source "$(dirname "$0")/_policies.sh"
EPISODES=10; POLICIES=()
for a in "$@"; do if [ "$a" = "--quick" ]; then EPISODES=1; else POLICIES+=("$a"); fi; done
[ ${#POLICIES[@]} = 0 ] && POLICIES=(v5)
for p in "${POLICIES[@]}"; do
    policy_files "$p"
    case "$p" in
        released) LEVEL=() ;;
        v2) LEVEL=(--fixed-level 0.10) ;;
        v4|v5) LEVEL=(--fixed-level 1.0) ;;
        *) echo "Table VII covers released, v2, v4 and v5 (no operating point recorded for $p)"; exit 1 ;;
    esac
    name=$p; [ "$EPISODES" = 1 ] && name=${p}_quick
    python finetune_velocity/run_dextoolbench_eval.py --name "$name" --config "$CONFIG" --checkpoint "$CKPT" \
        --episodes "$EPISODES" "${LEVEL[@]}"
done
