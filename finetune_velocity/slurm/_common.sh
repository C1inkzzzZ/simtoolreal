# Sourced by the sbatch scripts in this folder: environment for Isaac Gym on Zaratan compute nodes.
module load gcc/11.3.0  # gymtorch's JIT build needs GCC >= 9
# SIMTOOLREAL_DIR: another copy of the repo to run from (e.g. a clone in home while the group's scratch quota is full,
# devlog section 33.1); default the scratch checkout
cd "${SIMTOOLREAL_DIR:-$HOME/scratch.cmsc848x/simtoolreal}"
source .venv/bin/activate
export PYTHONPATH=$PWD
# Write each printed line to the log at once: a job stopped at its time limit otherwise loses Python's buffered output
# (play job 24321142 ran 25 min and its log had no statistics)
export PYTHONUNBUFFERED=1
mkdir -p logs
nvidia-smi
# GPU memory / utilization every 30 s, for sizing num_envs later
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
    > logs/gpu_${SLURM_JOB_ID}.csv &
