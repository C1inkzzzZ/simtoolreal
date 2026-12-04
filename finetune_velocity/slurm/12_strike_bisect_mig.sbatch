#!/bin/bash
# Force-task evaluation, diagnostic (README section 29.3): why the policies stop ~1.5 cm short of the lift goal
# (DexToolBench swing_down's first goal) in the strike evaluation, while dextoolbench/eval_isaacgym.py reaches all goals.
# One job, six runs of run_strike_eval.py, each changing one thing from the one before (released model, mallet hammer):
#   A  plain task class, DexToolBench goals, 1 env, env spacing 0.4, the nail table: what eval_isaacgym.py does
#   B  A with our table (table_narrow, no nail)
#   C  B with 16 envs, env spacing 1.2
#   D  C with our goals (lift, then the strike) instead of DexToolBench's
#   E  C in the evaluation class, fixture far below the floor (the extra actor and joint, no contact possible)
#   F  E with the fixture at the contact point P
#   sbatch finetune_velocity/slurm/12_strike_bisect_mig.sbatch
# Results: evals/strike_bisect/<A..F>.json; the log prints "goals reached" for each.
#SBATCH --job-name=strike_bisect
#SBATCH --account=cmsc848x-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
source finetune_velocity/slurm/_common.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CONFIG=${CONFIG:-pretrained_policy/config.yaml}
CKPT=${CKPT:-pretrained_policy/model.pth}
NAILTABLE="task.env.asset.table=urdf/table_narrow_nail.urdf"
run() {
    local name=$1; shift
    echo "==================== variant ${name}: $*"
    python finetune_velocity/force_eval/run_strike_eval.py --name ${name} --out evals/strike_bisect \
        --config ${CONFIG} --checkpoint ${CKPT} --hammer mallet_hammer --fixture gauge --speed 0.3 \
        --seconds ${EVAL_SECONDS:-15} "$@"
}
run A --plain-env --goals dtb --envs 1 --extra task.env.envSpacing=0.4 ${NAILTABLE}
run B --plain-env --goals dtb --envs 1 --extra task.env.envSpacing=0.4
run C --plain-env --goals dtb --envs 16
run D --plain-env --goals strike --envs 16
run E --goals dtb --envs 16 --fixture-away
run F --goals dtb --envs 16
echo "==================== summary"
grep -h -A1 "^== " logs/strike_bisect_${SLURM_JOB_ID}.out | grep -v "^--"
