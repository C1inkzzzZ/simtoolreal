# Velocity goals for SimToolReal (Isaac Gym)

This folder holds the Isaac Gym part of our CMSC848X project, *Velocity-Aware Goal Representations for Generalizable
Robotic Manipulation* (Leo Du, Dannuo Li). The question is whether adding a **target velocity** to the goals of
SimToolReal helps on force-related tasks.

SimToolReal's released policy grasps a tool with a dexterous hand and moves it through a sequence of goal poses. We
fine-tune that policy so that it also follows goal velocities. The final model, **V5**:
- follows a time-indexed reference trajectory of tool-head position, orientation and velocity;
- strikes a force gauge at the commanded speed (slope of contact speed on commanded speed 0.95, against -0.12 for
  the released policy; 69% vs. 4% speed-accurate strikes);
- keeps ordinary tool use (DexToolBench 96.4% vs 92.4%).

Everything here runs on the official SimToolReal Isaac Gym environment of this repository. The rest of the repository
is SimToolReal's own code; see the [main README](../README.md).

## Versions

Each version was fine-tuned from the one before; V1 starts from the released SimToolReal policy. The development log
and the code use the names in the second column.

| Report | Code / log | Training run (epochs) | Goal formulation |
|---|---|---|---|
| V1 | v1 | `20_vel_ft_v1` (6000) | single velocity goals: a lead-in waypoint, then a goal pose passed at a goal velocity |
| V2 | v2 | `31_vel_ft_v2` (3500) | as V1, denser reward, faster arm |
| V3 | v3 | `40_traj_v1` (3500) | smooth random trajectories with event-driven waypoints |
| V4 | v4 | `48_timed_a100_bounds` (3500) | time-indexed reference, per-step position and velocity tracking reward |
| **V5** | **v4.1** | `52_v41_a100` (2250) | as V4, with a scheduled curriculum that mixes easy and hard blocks |

## What is where

| Path | Contents |
|---|---|
| `../download_velocity_policies.py` | downloads the V1-V5 checkpoints from the GitHub release `Checkpoint` |
| `scripts/` | **start here**: one script per result of the report, plus training of V5 |
| `results/` | the evaluation results behind the report's tables and figure |
| `launch_from_pretrained.py`, `velocity.yaml`, `trajectory.yaml` | training and play launcher; V1-V2 and V3-V5 task settings (`trajectory.yaml` = V5's settings) |
| `../isaacgymenvs/tasks/simtoolreal/` | our environments: `velocity_env.py` (V1, V2), `trajectory_env.py` (V3), `timed_trajectory_env.py` (V4, V5), `trajectory_goals.py` (reference sampler), `strike_eval_env.py` (strike task) |
| `force_eval/` | strike evaluation: force gauge, hammer contact detection, metrics, video rendering |
| `run_dextoolbench_eval.py` | DexToolBench for one policy at its own operating point |
| `tools/`, `tests/` | analysis helpers; CPU tests |
| `slurm/` | the job scripts we ran on UMD's Zaratan cluster (account, modules and paths are cluster specific) |
| `docs/devlog.md` | the full development log: every design decision, run and result, V1 to V5 |
| `archive/` | configs, job scripts and test code of experiments after V5 (not in the report) |

## 1. Install

Requirements: Linux, an NVIDIA GPU, Python 3.8 and Isaac Gym Preview 4. NVIDIA requires a free registration to
download Isaac Gym.
- **Evaluation:** a GPU with 5 GB of memory is enough; we used a MIG slice of an A100.
- **Training:** one A100 (80 GB).

From the repository root, follow SimToolReal's Isaac Gym instructions in
[`docs/isaacgym_installation.md`](../docs/isaacgym_installation.md) ("Main Environment"). In short:

```bash
uv venv --python 3.8 && source .venv/bin/activate
uv pip install -e .
# Isaac Gym Preview 4, downloaded from NVIDIA and unpacked outside the repository:
cd /path/to/isaacgym/python && uv pip install -e . && cd -
cd rl_games && uv pip install -e . && cd -
```

Then download the released SimToolReal policy and our checkpoints:

```bash
python download_pretrained_policy.py      # pretrained_policy/  (the baseline, also needed by the launcher)
python download_velocity_policies.py      # velocity_policies/velocity_v1 ... velocity_v5  (~1.9 GB)
# or only the final model: python download_velocity_policies.py --versions 5
```

## 2. Check the results without a GPU

The results behind the report are in `results/`. These commands rebuild the tables and the momentum figure from them
and run the CPU tests. They need only `numpy` and `matplotlib`; the tests also need `torch`.

```bash
python finetune_velocity/scripts/make_figures.py       # prints Tables VI-VIII, writes evals/figures/fig_strike_momentum.png
python finetune_velocity/tests/test_strike.py           # strike geometry, reference and metrics
python finetune_velocity/tests/test_trajectories.py     # reference sampler and curriculum
```

## 3. Reproduce the results (GPU)

Every script runs from any directory, checks that the checkpoints it needs are downloaded, and has a `--quick` mode
that only checks that the pipeline runs.

| Report | Command | Time on one GPU | Output | Saved results |
|---|---|---|---|---|
| Table VI, Fig. 7: strike evaluation | `bash finetune_velocity/scripts/eval_strike.sh` | ~2 h | `evals/strike_eval/summary.md` | `results/strike_eval/` |
| Table VII: DexToolBench | `bash finetune_velocity/scripts/eval_dextoolbench.sh released v2 v4 v5` | ~1-2 h per policy | `evals/ft_<policy>/summary.txt` | `results/dextoolbench/` |
| Table VIII: reference tracking | `bash finetune_velocity/scripts/eval_tracking.sh` | 4 x 20 min | `evals/tracking/*.out` and a printed table | `results/tracking/` |
| Quick check of all three | `bash finetune_velocity/scripts/eval_strike.sh --quick`, then the same with `eval_dextoolbench.sh` and `eval_tracking.sh` | ~5-15 min each | | |

**Strike evaluation:**
- **Task:** the policy grasps a real hammer from DexToolBench (mallet 333 g, claw hammer 48 g), carries it above a
  force gauge (a plate on a vertical spring-damper) and strikes it at a commanded speed v* of 0.2, 0.3 and 0.4 m/s,
  with 32 environments per setting.
- **Goals:** V4 and V5 get the strike as a time-indexed reference with velocities. The released policy has no
  velocity input, so it gets the strike as pose goals, once with the last goal at the surface and once 2 cm past it.
- **Metrics:** contact speed, momentum at contact, the slope of contact speed on v*, and speed-accurate strikes
  (within 15% of v*).
- **Details:** devlog section 29.

Simulation is GPU-parallel, so a rerun matches the saved results closely but not always to the last digit.

**Names in the saved results.** They keep the run names used at the time:
- `v41` is V5;
- `ft_pretrained` is the released policy;
- `released (+2 cm)` is the released policy with its last goal 2 cm past the surface.

A new run with the scripts names V5 `v5`.

## 4. Train V5

```bash
bash finetune_velocity/scripts/train_v5.sh --quick     # 768 envs, 20 epochs: does training start?
bash finetune_velocity/scripts/train_v5.sh             # 24,576 envs; the report uses epoch 2250 (~6.5 h on an A100)
```

Training starts from V4 with the settings in `trajectory.yaml`, PPO with SAPG as in SimToolReal, and three changes
from SimToolReal's own fine-tuning setup:
- the arm's speed limit is raised 3.45 times;
- per-step domain randomization is off;
- the bounds-loss coefficient is 0.01.

Checkpoints go to `runs/<name>/nn/`. Earlier versions were trained the same way, each from the one before. Their
exact commands and settings are in `docs/devlog.md`; the handoff section at its top lists them.

## Notes

- **Velocity-window timing.** V3-V5 compare the measured head velocity with the reference velocity half a control
  step too early. `trajectory.yaml` keeps this (`timed.legacyVelCentre: true`) so that training and the tracking
  evaluation match the report. Devlog section 32.1 describes the fix, which only the archived experiments use.
  The strike and DexToolBench results do not depend on it.
- **Cluster scripts.** The files in `slurm/` are the job scripts we used, kept as a record. They assume Zaratan's
  account and modules; set `SIMTOOLREAL_DIR` to the repository path. The scripts in `scripts/` do not depend on a
  cluster.
- **Videos.** `force_eval/render_strike_video.py` renders a recorded strike episode offline (devlog section 34);
  recordings come from `run_strike_eval.py --record`.
