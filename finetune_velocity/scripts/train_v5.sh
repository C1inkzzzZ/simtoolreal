#!/bin/bash
# Train V5 from V4 as in the report (8-h job on one A100 80 GB; the report uses the checkpoint after 2,250 epochs,
# reached after ~6.5 h). Not needed to check the results: the trained checkpoints are downloaded with
# python download_velocity_policies.py. Settings: time-indexed reference task with the scheduled curriculum
# (finetune_velocity/trajectory.yaml), 24,576 environments, arm speed x3.45, per-step randomization off,
# bounds-loss coefficient 0.01, a checkpoint every 250 epochs under runs/<NAME>/nn/.
#
#   bash finetune_velocity/scripts/train_v5.sh                   # full run
#   bash finetune_velocity/scripts/train_v5.sh --quick           # 768 envs, 20 epochs: does training start?
#
# Earlier versions were trained the same way from the one before (V1 from the released policy); their commands and
# settings are in docs/devlog.md.
set -euo pipefail
source "$(dirname "$0")/_policies.sh"
policy_files released  # the launcher builds the task from the released policy's config.yaml
policy_files v4
if [ "${1:-}" = "--quick" ]; then ENVS=768; EPOCHS=20; NAME=91_v5_quick; else ENVS=24576; EPOCHS=3500; NAME=${NAME:-92_v5_retrain}; fi
python finetune_velocity/launch_from_pretrained.py --task timed --num-envs ${ENVS} --name ${NAME} \
    --checkpoint "$CKPT" --max-epochs ${EPOCHS} --save-every 250 --no-step-randomization \
    train.params.config.bounds_loss_coef=0.01
