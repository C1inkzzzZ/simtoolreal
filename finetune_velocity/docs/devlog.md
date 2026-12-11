# Development log: velocity goals for SimToolReal (Isaac Gym part of the CMSC848X project)

> **This is the chronological working log, kept as a record of how the design was reached.** To run the code, start
> with [`finetune_velocity/README.md`](../README.md).
>
> - **Version names:** the report's V1, V2, V3, V4 and V5 are called v1, v2, v3, v4 and **v4.1** here (V5 = v4.1,
>   run `52_v41_a100`, epoch 2250, the final model).
> - **After the final model:** sections 31-33 (v4.2, the actuation-limit test, v4.3 and its control run) are
>   experiments made after V5 and not part of the report; their configs and job scripts are in
>   `finetune_velocity/archive/`.
> - **Paths:** `runs/...`, `logs/...` and `evals/...` are the cluster working copy. The trained checkpoints are on the
>   GitHub release `Checkpoint` (`python download_velocity_policies.py`), the evaluation results of the report in
>   `finetune_velocity/results/`. The job scripts `finetune_velocity/slurm/12_...`, `14_...`, `15_...` and the configs
>   `trajectory_v42.yaml`, `trajectory_v43*.yaml` named below now live in `finetune_velocity/archive/`; the
>   actuation-limit test of section 32 (`oracle_*.py`, `13_oracle_mig.sbatch`, `test_oracle.py` and its analysis
>   tools) in `finetune_velocity/archive/actuation_limit_test/`.
> - **Velocity-window timing:** `trajectory.yaml` holds V5's settings exactly, including `timed.legacyVelCentre: true`.
>   Section 33 made the timing fix (`false`) the default for the later runs; that no longer holds, and the archived
>   v4.3 configs set it themselves.

Research question: **does giving the policy a goal velocity in addition to the goal pose (pose + orientation + velocity
goal) help force-sensitive tool tasks?**
This step covers training only: fine-tuning the released Isaac Gym policy so that it passes through a given pose at a
given velocity.

> **Current status (branch `trajectory-goals`):** v1 and v2 (sections 1–13) used single lead-in + strike goals. Their
> goal sequences turned out to be dynamically inconsistent (section 13), so the current version, **v3**, uses smooth
> random trajectories with a velocity at every waypoint: design in section 14, environment in section 15, smoke tests
> and fixes in section 16, settings guide in section 17, start-model choice in section 18. **Section 19 summarizes the
> v3 main run and the evaluation plan; section 20 has the v3 results; sections 21–22 the official setup and what play runs showed; section 23 the current version, v4 (time-indexed reference); section 24 smoke stage 1; section 25 the bounds-loss fix and the main v4 run; section 26 its results; section 27 v4.1, the scheduled curriculum; sections 28-30 its results, the force evaluation and DexToolBench;
> section 31 v4.2, phase weighting, speed changes inside blocks and less arm exploration; section 32 the
> actuation-limit test and an offline review; section 33 v4.3 and its control run (current).**


### Overview of everything tried so far (details in the sections named)

The comparison baseline throughout is the **released SimToolReal model**; the question is whether adding goal
velocities makes the policy better at force tasks (e.g. hammering), which need abrupt acceleration, abrupt
deceleration and velocity changes at contact, none of which the released model was trained on.

| Version | What it tried | Result | Sections |
|---|---|---|---|
| v1 | Half of the goals become velocity goals (a lead-in point, then a strike point to pass at a given velocity); velocity inputs added by zero-weight widening; from the released model, A100, 6000 epochs | Velocity success 0.18 → 0.45, curriculum never left level 0; mainly direction errors (~33°); static success 0.89 | 1–9 |
| v2 | Denser reward, faster arm (×1.95), from v1, 3500 epochs | Velocity success 0.45–0.48, level 0.10; DexToolBench 95.4% vs released 92.4% (no forgetting) | 10–12, 18 |
| diagnosis | Where does the lateral offset come from? | The lead-in/strike goal sequences are dynamically inconsistent → move to smooth trajectories | 13 |
| v3 | Smooth random trajectories, a velocity at every waypoint; the goal moves on when the tool reaches a waypoint (event-driven); from v2, A100, 3500 epochs | Stuck at level 0.05, waypoint success 0.45; the velocity input was not used (cruise slope ~0); the tool rushed (speed 1.0 → 1.23 × goal) | 14–20 |
| v3.1 | 3-step velocity window, per-step velocity penalty, preview of later waypoints, lead / sliding goal options; MIG pilots | No learning; the jitter hypothesis was mostly wrong | 20 |
| review | Official training setup (paper, repo), deterministic play runs | Per-step domain randomization caused about half the sideways velocity; the arm speed limit capped speed; the released policy drives the arm saturated (bang-bang) ~80% of the time | 21–22 |
| v3.2 | Per-step randomization off, arm ×3.45; MIG pilots | Rushing persisted: with event-driven goals, arriving earlier always brings later rewards sooner | 22–23 |
| v4 | Time-indexed reference: the goal follows a clock, reward for tracking position and velocity every step, preview 0.1/0.25/0.5 s; abrupt speed-up / slow-down ramps added | Untrained play: ~1.2 cm tracking, no lag, no rushing, cruise slope ~1; ×6 arm worse than ×3.45 | 23–24 |
| v4 + bounds | Training with the official bounds loss let the arm action means drift to ~±4 and made the policy worse within 250 epochs; `bounds_loss_coef=0.01` | No longer degrades; arm no longer bang-bang (saturation 0.71 → 0.28); 1-h pilots too small to show learning. **Running now:** A100 main run + 8-h MIG pilot as an early warning | 25 |
| v4 main run | A100, 3500 epochs from v3 with the bounds fix | Level 0: smooth speed control learned (track success 0.80, arm saturation 0.075); level 1 barely better: the curriculum never left level 0, so no abrupt ramps in training | 26 |
| v4.1 | Scheduled curriculum: L_max rises on a schedule with a lost-rate brake, each block draws its level in [0, L_max]; A100 from run 48 | Level 0 kept; level 1 slightly better (lost 0.39 → 0.37, d 3.04 → 2.71 cm); decelerating error unchanged (0.14 m/s); half the training speed | 27–28 |
| force eval | Isaac Gym force tasks for the released model, v4, v4.1: the hammer strikes a force gauge (spring-damper plate) or a nail at a commanded speed v\* (0.2-0.4 m/s) | Third run (29.6): v4.1 strikes the mallet at the commanded speed (slope 0.95, error 10%, momentum 0.08 → 0.15 N·s), v4 does so with the claw (slope 0.74, error 6%) but saturates at ~0.29 m/s with the mallet; the released model places the hammer at ~0.1 m/s (claw ~0.04) whatever is commanded. The timed policies land 1.6-1.9 cm from the target (released 0.4-0.7 cm). At these speeds fixture readings are dominated by pressing after contact | 29–29.6 |
| DexToolBench v4 / v4.1 | 24 pairs × 10 episodes, static pose goals, as section 18 | v4 95.7%, v4.1 96.4% (released 92.4%, v2 95.4%): no forgetting; spatula the only weaker category (v4.1 flat_spatula serve_plate 18.8%) | 30 |
| v4.2 | From v4.1: accelerating / decelerating steps and 0.15 s after them pay 5 × the tracking reward; 1-4 speed changes inside most blocks (slow / fast plateaus, stop and go); arm exploration σ 1.3 → 0.5; level grid 0.25 for speed | Pilot (2000 epochs): decelerating \|dv\| at level 1 0.139 → 0.130 m/s (target ≤ 0.10); lost rate on its own blocks 0.28 → 0.36. Ablations: the decelerating gain comes from the phase weighting; every run (any change left out) loses robustness. Control run postponed | 31–31.2 |
| Actuation-limit test | v4.1 at level 1 with the arm replaced by a scripted controller that knows the reference (16 settings) while moving: can any arm command stop much better than 0.139 m/s? | Job 13: the scripted arm could not even cruise (inconclusive). Offline review: the arm could track level 1 far better (floor ~0.01 m/s vs 0.14); the level-1 reward kernels (σ annealed to the success thresholds) are flat over the policy's errors; half-step timing error in the velocity comparison | 32–32.1 |
| v4.3 | From v4.1: wide + narrow tracking kernels (the wide half keeps paying for improvement at level 1), phase weighting 5 ×, the timing fix; against a control run (v4.1 continued as long, timing fix only) | v4.3 no better than the control at level 1; the control (v4.1 continued at full difficulty) tracks better (decelerating \|dv\| 0.147 → 0.117) but both lost the speed-controlled strike (slope ≈ 0). **Final model: v4.1** | 33–33.2 |

Deferred: Leo's sweep task; a pose-only control run (only if v4 beats the released model on force tasks); higher top
speeds.


### Handoff: current state and how to continue (read this first)

**Where things are.** On Zaratan: `cd ~/scratch.cmsc848x/simtoolreal && source .venv/bin/activate`; branch
`trajectory-goals` (run `git pull` before submitting jobs). Code and docs are in the repo; checkpoints and logs are
only on Zaratan (`runs/`, `logs/`; not in git).

**Checkpoints** (each version starts from the one above it, except v1 from the released model):

| Version | Checkpoint | What it is |
|---|---|---|
| v1 | `runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth` | velocity goals (lead-in + strike), sections 1–9 |
| v2 | `runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth` | denser reward, faster arm; DexToolBench 95.4% (sec. 18) |
| v3 | `runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth` | event-driven smooth trajectories (sec. 14–20) |
| v4 | `runs/48_timed_a100_bounds/nn/last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth` | time-indexed reference, bounds fix; level 0 only (sec. 23–26) |
| **v4.1 (latest)** | `runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth` | scheduled curriculum with per-block difficulty (sec. 27–28) |

`runs/<name>/nn/<name>.pth` (no `last_` prefix) is rl_games' best-reward checkpoint; once the task gets harder the
reward falls, so it is an early one. Use the `last_<name>_ep_<N>_...` files.

**Where it stands** (sec. 28): v4.1 tracks smooth references well (level 0: track success 0.80, d 1.3 cm, static
0.96) and improved a little at level 1 (lost 0.39 → 0.37, d 3.0 → 2.7 cm). The decelerating velocity error at
level 1 (0.14 m/s, twice the steady error) has not improved in any version, and abrupt deceleration is the
capability the project needs. The comparison baseline throughout is the released SimToolReal model. Force-task
evaluation (strike a force gauge / a nail, impulse and contact speed against the commanded speed) is built and
validated piece by piece (sec. 29–29.3); its first full run is job 11 (sec. 29.3).

**Now (sec. 31-31.1):** v4.2 takes up all four options below at once. Its MIG pilot improved the decelerating error
only a little (0.139 → 0.130 m/s) and lost robustness; three ablations (one change left out each) are next. The options as they were written after sec. 28:
1. Weight the tracking reward by phase: decelerating steps are ~3% of moving steps, so they carry ~3% of the reward.
   Give accelerating / decelerating steps more weight (e.g. so that they carry ~25%). Small change, tests that
   hypothesis directly.
2. More speed changes per trajectory (stop-and-go, several cruise speeds), so there are more decelerating steps.
   Needs sampler changes.
3. Lower the arm's exploration σ (≈ 1.3, wider than the action range; never changed by training).
4. Speed: v4.1 trains at half the speed of v4 (per-level sampler calls, sec. 28), so a 3500-epoch A100 run does not
   fit in 8 h (2785 epochs did). Needed whichever option is chosen.

**Things to know before running anything:**
- Every v4+ run passes `train.params.config.bounds_loss_coef=0.01` in `EXTRA` (it is not in a config file) and
  `NODR=1` (per-step randomization off). Without the bounds fix the policy gets worse within 250 epochs (sec. 25).
- Start-up takes ~15 min before the `override` lines appear in the log; check them before waiting for results.
- Training statistics use sampled actions (σ ≈ 1.3) and read much worse than the policy is (level 0: ~0.2 vs 0.80).
  Judge a checkpoint by deterministic play.
- A 1-h MIG pilot (~25 M frames) shows whether something breaks, not whether the policy learns (sec. 25).
- Check how a job ended with `sacct -j <id> --format=JobID,JobName%15,State,Elapsed,ExitCode -X`.

**Commands** (job logs go to `logs/`; replace `<...>`):
```bash
CK=runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth
# 1-h MIG smoke test from the latest checkpoint
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,EPOCHS=2000,EXTRA="train.params.config.bounds_loss_coef=0.01 <more overrides>" \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# A100 run (24576 envs, up to 3500 epochs, 8-h limit)
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
grep -E "^override|SCHEDULED" logs/traj_ft_<job id>.out        # after ~15 min (pilots: logs/traj_pilot_<job id>.out)
# deterministic play at levels 1 and 0 (25 min each, 384 envs)
for L in 1.0 0.0; do sbatch --export=ALL,NAME=<name>_L${L},CKPT=<checkpoint>,NODR=1,LEVEL=${L} finetune_velocity/slurm/8_play_traj_mig.sbatch; done
python finetune_velocity/tools/summarize_play.py <job id 1> <job id 2>   # means over the play logs
python finetune_velocity/tools/summarize_tb.py <run name>                # training curves in 8 segments
python finetune_velocity/tests/test_trajectories.py                      # CPU tests (20)
# v4.2 pilot: tests, 2000 epochs from v4.1, play at level 1 against v4.1 (sec. 31)
sbatch --export=ALL,NAME=60_v42_pilot finetune_velocity/slurm/12_pilot_v42_mig.sbatch
# v4.2 A100 run
sbatch --export=ALL,NAME=<run name>,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v42.yaml,ARMSIGMA=0.5,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
```

---

## 1. Approach

1. Instead of training from scratch, we continue from the released checkpoint (DexToolBench baseline: 93.3% overall)
   and change only what velocity goals require. The policy's existing grasping, transport and pose-tracking skills are
   reused as they are.
2. Half of the goals stay official static goals, with the official rules unchanged; the other half become velocity
   goals. The static goals prevent forgetting: the fine-tuned policy should still solve DexToolBench.
3. The velocity design follows Leo's MuJoCo setup wherever possible, since it is already validated there
   (pose-velocity: plate 76% / nail 96% / sweep 58%). It deviates only where SimToolReal's structure requires it; each
   such place is explained below.
4. The new observations enter the network through zero-weight widening: at the start of fine-tuning, the policy and the
   critic output exactly what the released ones output, and they learn to use the velocity inputs from there.

---

## 2. Files

| File | Content |
|---|---|
| `isaacgymenvs/tasks/simtoolreal/velocity_env.py` | New task `SimToolRealVelocity` (subclass of the official `SimToolReal`): goals, reward, observations, arm speed, curriculum, logging |
| `isaacgymenvs/tasks/simtoolreal/velocity_goals.py` | Pure torch functions, no Isaac Gym dependency, testable on CPU: cone sampling, velocity-goal sampling, velocity matching, curriculum |
| `isaacgymenvs/tasks/simtoolreal/env.py` | Only two empty hooks added (`_extra_obs_type_sizes`, `_add_extra_obs`); official behaviour unchanged |
| `isaacgymenvs/tasks/__init__.py` | Registers `SimToolRealVelocity` |
| `finetune_velocity/velocity.yaml` | All velocity-goal parameters (each can be overridden on the command line) |
| `finetune_velocity/expand_checkpoint.py` | Zero-weight widening of the checkpoint, with a check that old weights are unchanged and the new columns are zero |
| `finetune_velocity/launch_from_pretrained.py` | Launcher: `--task static` (the earlier sanity runs) or `--task velocity`; widens the checkpoint automatically, critic warmup, strict critic loading |
| `finetune_velocity/slurm/*.sbatch` | Zero-init check (MIG), smoke test (MIG), v1 main run (full A100), v2 main run (full A100, section 11) |
| `finetune_velocity/tests/test_cpu.py` | CPU unit tests, including a numerical check that widening leaves the outputs unchanged |
| `dextoolbench/eval_isaacgym.py` | Camera sensors off (compute nodes have no graphics device); new `--extra-overrides` argument |

---

## 3. Changes and rationale

### 3.1 Goal types: 50% static + 50% velocity

Whenever a new goal is drawn (except the first goal of an episode, which includes picking the tool up), it becomes a
velocity goal with probability `velocityGoalProb = 0.5`; otherwise it is an official static goal.

- **Static goals (v_g = 0)** follow the official rule exactly:
  - The goal is reached when the keypoint distance ≤ `successTolerance × keypointScale` = 0.01 × 1.5 = 1.5 cm,
    accumulated over 10 steps.
  - Each step near the goal pays 1000/10 = 100.
  - Why: this is what the released checkpoint was trained on. Keeping it unchanged preserves what the policy already
    knows, and DexToolBench results stay directly comparable to the baseline.
- **Velocity goals** have two stages, a **lead-in** and then a **strike** (see 3.2).
  - Why 50%: velocity goals need enough samples to be learned, while static goals need a large enough share to
    prevent forgetting. We start at 1:1 and adjust if the static success rate drops noticeably.
- **The first goal stays static** (`velocityOnFirstGoal: False`). It includes picking the tool up from the table,
  which is hard enough on its own without a velocity requirement on top.

### 3.2 Velocity-goal geometry (strike + lead-in)

1. **Strike pose**: drawn with the official delta sampler, like a normal goal: ≤ 10 cm translation and ≤ 90°
   rotation from the previous goal, clamped to the official target volume.
   - Why: same distribution as the official goals, so the pose changes are familiar to the policy.
2. **Direction d**: uniform within a cone around the head's face axis. The cone angle widens from 30° to 180° over
   the curriculum (Leo's `vel_cone_deg`).
   - 30° means striking with the head's face; at 180° any direction is allowed, which covers sweeping and scraping.
3. **25% steep downward strikes** (d_z ≤ −0.85, Leo's `down_frac` / `down_max_z`): a downward direction is drawn
   first, then the tool is turned by the smallest rotation that brings its head axis within the cone of d.
   - Why: in random orientations the head axis almost never points down, so without forcing them, downward strikes
     (like hammering a nail) would be very rare in training. Leo's setup does the same.
4. **Lead-in waypoint**: 12 cm behind the strike pose (along −d), with the strike orientation.
   - It counts as reached at a keypoint distance ≤ 3 cm, with no hold and no bonus (the keypoint progress reward still
     applies). The goal then switches to the strike.
   - Why a lead-in: the policy needs a run-up to be at the goal velocity when it reaches the strike pose. Without one,
     the shortest path often comes in from the side, with the wrong velocity direction.
   - Why no hold: the policy should be able to pass through the lead-in while already moving.
5. **Feasibility check**:
   - The strike tool origin must lie inside the official target volume.
   - The lead-in and follow-through points (follow-through: 8 cm past the strike) may leave the volume by at most
     `volumeMargin = 10 cm`. This margin was added after the smoke test; see section 8.
   - The head center of all three points must be above `minHeadZ = 0.58 m` (the table top is at about 0.53 m).
   - Each goal tries 8 candidates and takes the first feasible one. If none is feasible, it falls back to a static goal.
   - Why: there is room for a run-up before the strike and for follow-through after it, and the head is never asked to
     go through the table. `vel/infeasible_frac` logs the fallback rate.
6. **Speed**: drawn from U(speedLo, speedHi), raised by the curriculum from 0.15–0.35 m/s to Leo's 0.3–0.6 m/s. The
   start range was originally 0.05–0.15 m/s and was raised after the smoke test; see section 8.

**Head face axis per tool type.** The tool frame has its origin at the handle center, with +x pointing from the handle
to the head. Defaults are in `velocity_env.DEFAULT_HEAD_AXIS` and can be changed through `headAxis` in the yaml.

| Type | Axis | Two faces | Why |
|---|---|---|---|
| hammer | +y | yes | The hammer head is long along y, with a striking face at each end |
| screwdriver / marker | +x | no | The tip points along the handle |
| spatula | +x | no | The blade pushes out along +x |
| eraser / brush | +z | yes | Normal of the large flat faces (erasers and brushes work with a flat face) |

These axes are my judgment from the geometry, not an official definition. Since the cone eventually widens to 180°,
they only shape the direction distribution early in the curriculum.

### 3.3 Attempt rule: keypoint distance ≤ eps_kp (6 cm → 3 cm)

During the strike stage, the first step with keypoint distance ≤ `epsKp` is the attempt. The velocity reward is paid
once on that step, and then the next goal is drawn.

- The threshold is compared directly with the official fixed-size keypoint distance (`keypoints_max_dist_fixed_size`),
  **without multiplying by keypointScale 1.5**.
  - Why: the official rule uses `success_tolerance × 1.5` because its tolerance is defined before scaling. Leo's
    `eps_kp` is already a direct distance (6 → 3 cm); multiplying by 1.5 again would give 9 → 4.5 cm, which would not
    match his setting.
- Why start at 6 cm rather than the official curriculum's starting 11 cm: Leo found that with a large threshold, the
  attempt fires too early, while the head is still lining up near the lead-in. The oracle succeeded only 42% of the
  time at 0.11, against 94% at 0.06.
- Static goals keep the official 1.5 cm / 10-step hold rule.

### 3.4 Velocity reward: `1000 × exp(−|v_head − v_g| / (σ |v_g|))`, paid once at the attempt

- The formula matches Leo's code (`rewards.velocity_match`): the error is **linear**. **The squared form in the midterm
  report is a typo and should be corrected.**
- σ (`sigmaFrac`) tightens from 1.0 to 0.25 (Leo's final value) over the curriculum.
  - Why: at the start the policy barely controls its speed on purpose. With a small σ the reward would be near 0 and
    give no gradient signal. With σ = 1, a velocity error as large as the goal speed still earns 37%.
- Dividing by |v_g| makes the error relative, so fast and slow goals are about equally hard.
- **Velocity success** (used by the curriculum and the logs, not by the reward): an attempt with
  |dv| < epsVFrac × |v_g|, where epsVFrac tightens from 0.6 to 0.25 (Leo's `eps_v_frac`).

### 3.5 Velocity measured at the head center; keypoints stay at the official handle center

- **Keypoints unchanged**: the official 4 keypoints are centered on the handle, and they are themselves policy inputs
  (`keypoints_rel_goal`, `keypoints_rel_palm`). Moving them to the head, as in Leo's setup, would change the meaning of
  existing inputs and amount to discarding the pretrained weights.
- **Velocity at the head center**: what a strike does depends on the head's velocity, not the handle center's. The two
  differ a lot when the tool rotates (v_head = v_obj + ω × r_head).
  - **Head offset**: r_head = (handle_len/2 + head_len_x/2, 0, 0), read back from the generated URDFs (the official
    generator does not return head sizes). For the eraser, which has no head, the handle center is used.
  - **Measurement**: the finite difference of the head position over one control step (1/60 s), rather than the root
    state velocity.
  - Why: PhysX's root linear velocity may be the velocity of the center of mass rather than of the frame origin (the
    tool's center of mass is shifted toward the head). The finite difference does not depend on that convention.
  - Right after a reset there is no previous position, so that one step uses the analytic estimate
    v_obj + ω × R r_head.
- **Side effect**: the attempt is decided by the handle-centered keypoints, while the velocity is measured at the head.
  At a keypoint distance ≤ 3 cm the orientation error is about ≤ 16°, so the head position error is within a few
  centimeters. `vel/head_err_at_attempt` logs the actual head position error at each attempt. If it turns out large,
  a head-error condition can be added to the attempt rule later.

### 3.6 Arm speed: why it is raised, and why not with the official tyler curriculum

- The official joint-target change per step is `armMovingAverage × dofSpeedScale × dt × a` = 0.1 × 1.5 / 60 =
  0.0025 rad. At full action that is only about **0.15 rad/s**, far from what 0.3–0.6 m/s strikes need. (Despite its
  name, `hand_dof_speed_scale` in the code applies to the 7 arm joints.)
- What we do: the curriculum multiplies this speed by `armSpeedMult`, from 1.5× up to 6× (about 0.9 rad/s). Static goals
  use the same arm speed, since there is only one policy.
- Why not the official tyler curriculum (`dofSpeedScaleFinal`, etc.):
  1. It advances on "average success ratio over the episode's 50 goals > 0.6", which has nothing to do with velocity
     performance.
  2. It limits advancement by wall-clock minutes, so MIG and A100 runs would behave differently.
  3. It also drives several "gradually turn off observations" switches, which would be confounded with our change.
  We use the velocity-gated curriculum below instead; the official tyler curriculum is left as it is.
- The starting arm speed was to be checked in the smoke test via `vel/speed_ratio` (|v_head|/|v_g|): if it were far
  below 1 at level 0, the arm would be too slow and the start of `armSpeedMult` should be raised. (It turned out to be
  the opposite; see section 8.)

### 3.7 Curriculum: one level drives every velocity parameter

A level ∈ [0, 1] linearly interpolates σ, epsVFrac, epsKp, the cone angle, the speed range and the arm-speed multiplier
together (as in Leo's `CurriculumCfg`).

- **Decisions in blocks**: every `minSamples = 2048` finished velocity goals, the velocity success rate of that block
  decides:
  - ≥ 0.5: level up by 0.05;
  - < 0.2: level down by 0.05;
  - otherwise unchanged.
  The thresholds are Leo's. The counters are then cleared for the next block.
- **Static guard**: the level may only go up while static goals succeed at least 50% of the time, so velocity is never
  bought with the existing skills.
- At least 160 control steps (about 10 PPO epochs) separate two level changes, so the policy has time to adapt.
- The level is stored in the checkpoint's env state and restored with `--load-mode resume`. For evaluation it is fixed
  with `curriculum.fixedLevel`.

### 3.8 New observations: v_g, v_head, v_head − v_g (9 dims, divided by 0.5 m/s)

- Appended after the original 140 dims, for both the policy and the critic (the critic gets them after its 162-dim
  state).
- **v_head − v_g** could be computed from the other two, but giving the error directly helps the network learn to
  correct it faster.
- **During the lead-in, the strike's v_g is already shown**, so the policy can start accelerating; that is the purpose
  of the lead-in.
- **Manual scaling by 0.5 m/s**: the official input normalizer (RunningMeanStd) has accumulated a huge number of
  samples, so the mean and variance of the new dims barely move and effectively stay at their initial values (0, 1).
  The values are therefore scaled by hand to around 1 (0.6 m/s → 1.2).
- **No extra noise** ("clean" values), but the whole observation vector still goes through the official random delay
  queue (the observation-delay DR is kept).
- **One deviation from the plan we agreed on**: the critic also gets a 2-dim `velocity_phase` (one-hot lead-in /
  strike); the policy does not.
  - Why: the value of the lead-in and the strike differs by a 0–1000 bonus, so a critic that cannot tell the stages
    apart gives noisier value estimates.
  - The policy does not need it: in both stages the action is "move toward the goal at v_g".
  - This only affects the critic's input, and it is zero-initialized as well.

### 3.9 Zero-weight widening of the checkpoint

- **Network inputs**: the actor's LSTM reads [obs 140 | SAPG params 32], and the critic's MLP reads
  [state 162 | SAPG params 32]. rl_games appends a block id to the env observation, and the network replaces it with
  that block's learned 32-dim vector.
- **Where the new dims go**: column 140 of the first weight matrix (162 for the critic), **before** the 32 SAPG-param
  columns. The script inserts zero columns there and gives the normalizer mean 0 and variance 1 for the new dims.
- **Result**: whatever the new inputs contain, the first layer's pre-activations are unchanged, so the outputs are
  exactly those of the released model. This is checked numerically with mock LSTM and MLP networks in
  `tests/test_cpu.py`, and in the real environment by `1_zero_init_check`.
- **Strict critic loading**: rl_games' weights mode silently skips loading the critic when its shapes do not match,
  which would hide a widening mistake. The launcher loads it strictly instead: any mismatch raises an error.
- **Weights only**: the optimizer state and the rest are dropped, so the widened file can only be loaded with
  `--load-mode weights`.

### 3.10 Critic warmup: the first 20 epochs train only the critic

- The new task has a different return distribution (an extra one-time velocity bonus), so the old critic's values are
  biased. Updating the policy right away could let badly biased advantages pull the pretrained policy off course
  first.
- **Implementation**: for the first 20 epochs, the actor's learning rate is set to 0. The critic has its own optimizer
  and trains normally.
- Note: the adaptive learning-rate schedule keeps raising the lr while the KL is 0. The lr is therefore reset to the
  base value after every warmup epoch, so that warmup does not end with a huge learning rate.

### 3.11 What stays official

- **Domain randomization**: action and observation delays and object-state noise all stay official. The official DR
  includes random velocity impulses on the object, which occasionally disturb an attempt; this is kept on purpose.
- **`successTolerance` is fixed at 0.01**: the official config starts its tolerance curriculum at 0.075. The 0.01 the
  checkpoint reached is stored in the env state, which weights mode does not restore (confirmed in the sanity runs).
- **Per-goal timer**: the timer (600 steps) also resets when the lead-in is reached, so the strike stage gets its full
  time.
- **`successes` count**: static successes + strike attempts, i.e. goals reached. This keeps the official meaning of
  "at most 50 goals per episode"; velocity quality is tracked separately.

### 3.12 Training hyperparameters

| Item | Value | Why |
|---|---|---|
| Envs | 12288 (6 SAPG blocks × 2048) | The checkpoint fixes 6 blocks. 6144 envs used about 12 GB in our test; 12288 leaves headroom on a 40 GB A100. The official setup appears to use 24576 envs (6 × 4096), which would not fit in 40 GB. |
| Actor learning rate | 5e-5 (official 1e-4) | Smaller steps when fine-tuning, to reduce forgetting |
| Critic warmup | 20 epochs | See 3.10 |
| Load mode | weights | Fresh optimizer, epoch starts at 0 |

---

## 4. Comparison with Leo's pose-velocity implementation

| Item | Leo (MuJoCo) | This implementation (Isaac Gym fine-tuning) | Reason |
|---|---|---|---|
| Keypoint center | Tool head | Handle center (official) | Keypoints are inputs of the pretrained policy |
| Velocity measured at | Tool head | Tool head (finite difference) | Same |
| Reward | 1000·exp(−\|dv\|/(σ\|v_g\|)), σ = 0.25 | Same formula, σ from 1.0 → 0.25 | Starts from a pretrained policy, so the signal starts loose |
| Attempt threshold | eps_kp 6 → 3 cm | Same | — |
| After the attempt | Episode ends | Next goal (episode continues) | Official episodes have many goals |
| Static goals | A separate baseline | 50% mixed into the same training run | Prevent forgetting |
| Lead-in | Reachability check point | Explicit intermediate goal (12 cm, no hold) | The official policy only knows "reach a pose", so it needs a point to reach first |
| Training | BC (DAgger) + PPO | PPO only, from the official weights | We already have a policy that can manipulate |
| Actions | Head twist / joints | Official joint targets + arm-speed multiplier | Action space unchanged |

---

## 5. Running on Zaratan

```bash
cd ~/scratch.cmsc848x/simtoolreal
source .venv/bin/activate
git fetch origin && git checkout velocity-finetune

# 1. CPU tests (the login node is enough)
python finetune_velocity/tests/test_cpu.py

# 2. Zero-init check (MIG slice, about 10 minutes)
sbatch finetune_velocity/slurm/1_zero_init_check_mig.sbatch
# 3. Smoke test (MIG slice, about 7 minutes); a re-run under a new name:
#    sbatch --export=ALL,NAME=12_vel_smoke2 finetune_velocity/slurm/2_smoke_mig.sbatch
sbatch finetune_velocity/slurm/2_smoke_mig.sbatch
# 4. Only when 2 and 3 look right: the main run (full A100, queues)
sbatch finetune_velocity/slurm/3_train_a100.sbatch
```

The first velocity run creates `pretrained_policy/model_velocity_obs149.pth` (the widened weights); later runs reuse it.

**What to check**

- **Zero-init check**: `successes` and `true_objective_mean` should be close to those of `00_ft_sanity_tol1` at the same
  point (both use 768 envs). If they are clearly worse, the widening or the observation wiring is wrong; do not go on.
- **Smoke test**:
  - a `[velocity] ...` line every 80 steps;
  - `infeasible` well below 0.3;
  - `attempts` > 0;
  - no NaN, no crash;
  - note the fps.
- **Main run**: watch whether `vel/level` rises, and watch:
  - `vel/success_rate`;
  - `static/success_rate`, which should not drop noticeably;
  - `vel/speed_ratio`, which should approach 1;
  - `vel/head_err_at_attempt`.

**DexToolBench evaluation of a fine-tuned policy** (static tasks; fixed goal trajectories turn velocity goals off
automatically):

```bash
python dextoolbench/eval_isaacgym.py ... --config-path runs/20_vel_ft_v1/config.yaml \
    --checkpoint-path runs/20_vel_ft_v1/nn/<ckpt>.pth \
    --extra-overrides task.env.velocity.curriculum.fixedLevel=<vel/level at the end of training>
```

`fixedLevel` sets the arm-speed multiplier. It must match the level at the end of training, otherwise the policy runs
at an arm speed it was not trained with.

To run all 24 object/task pairs in one job (10 episodes each, the same protocol as the official
`run_all_evals_isaacgym.py`) and write a summary to `evals/ft_<name>/summary.txt`:

```bash
sbatch --export=ALL,NAME=v2,CFG=runs/31_vel_ft_v2/config.yaml,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth,LEVEL=0.10 \
    finetune_velocity/slurm/5_eval_dextoolbench_mig.sbatch
python finetune_velocity/run_dextoolbench_eval.py --summarize evals/ft_v2 evals/ft_pretrained   # compare
```

---

## 6. Logged metrics (TensorBoard: `runs/<name>/summaries`)

| Metric | Meaning |
|---|---|
| `vel/level` and `vel/sigma_frac`, `eps_kp`, `cone_deg`, `speed_hi`, `arm_speed_mult` | Current curriculum level and the parameters it sets |
| `vel/success_rate` | Velocity successes / finished velocity goals (drives the curriculum) |
| `vel/attempt_rate` | Fraction of velocity goals with an attempt (for the rest, the episode ended during the lead-in or the strike) |
| `vel/q_v`, `vel/dv_rel`, `vel/speed_ratio`, `vel/cos_dir` | At the attempt: velocity match, relative error, speed ratio, direction cosine |
| `vel/head_err_at_attempt`, `vel/kp_dist_at_attempt` | At the attempt: head position error, keypoint distance |
| `vel/infeasible_frac` | Fraction of velocity goals that fell back to static goals because they were infeasible |
| `vel/down_frac_of_attempts`, `vel/down_success_given_attempt` | Share of downward strikes among attempts, and their success rate |
| `vel/fd_vs_analytic_rel` | At the attempt: \|finite-difference − analytic head velocity\| / \|v_g\| (cross-check, see section 8) |
| `static/success_rate` | Static-goal success rate (the main forgetting metric) |
| `kp_rew/*`, `bonus/*` | Keypoint reward and bonus split by goal type |
| `successes`, `success_ratio` | Official metrics (goals reached per episode) |

---

## 7. Known risks and open questions

1. **Is the arm fast enough at level 0?** Check `vel/speed_ratio` in the smoke test. (Answered: it is; see section 8.)
2. **Feasibility of downward strikes**: with the head pointing down, the feasibility check fails more often, so the
   realized share of downward strikes may be below 25% (`vel/down_frac_of_attempts`).
3. **Head axis choices**, especially for brush and eraser, are my judgment and can be changed in the yaml.
4. **Observation delay**: the official env delays the whole observation vector randomly (by up to a few steps). This
   makes v_head lag and may limit velocity accuracy. If needed, the delay could be turned off for the velocity terms
   only, as an ablation.
5. **The attempt and the head position do not match exactly** (see 3.5); watch `vel/head_err_at_attempt`.
6. **Velocity-task evaluation** (plate / nail / sweep) has not been ported to Isaac Gym yet; that is the next step.
   Until then, the `vel/*` training metrics are the main evidence.

---

## 8. Smoke test (v1) results and the adjustments that followed

**Zero-init check** (`10_vel_zero_init`: 768 envs, 60 epochs, actor frozen, velocity goals off, arm speed ×1):

| | Widened model | Released model (`00_ft_sanity_tol1`, same point) |
|---|---|---|
| successes | 0.875 | 0.914 |
| true_objective_mean | 8.10 | 7.48 |
| Static success rate | 0.887 | — |

The two agree within random variation, so the zero-weight widening is correct. Also, since the critic is loaded
strictly, the run finishing at all shows that the shapes match exactly.

**Smoke test** (`11_vel_smoke`: 768 envs, 150 epochs, the first 20 critic only): the whole pipeline ran end to end, with
no crash and no NaN.

| Metric | Observed | Reading |
|---|---|---|
| Static success rate | 0.86–0.95 | Close to the zero-init check; velocity goals did not break existing skills |
| attempt_rate | 0.84–1.0 | Almost every velocity goal reaches the strike pose |
| head_err_at_attempt | 4.5–5 cm | Head position error at the attempt is within the 6 cm threshold |
| Share of downward strikes | 0.28 | Close to the intended 25% |
| **infeasible_frac** | **0.42–0.69** | More than half of the velocity goals fell back to static goals; only about 17% of steps were spent on velocity goals |
| **speed_ratio** | **3.4–5.3** | At the attempt the head moves 4–5× the goal speed, about 0.4 m/s |
| q_v | 0.05–0.15 | Very weak reward signal (about 50–150 per attempt) |
| level | Stayed at 0 | Expected within 150 epochs |

**Adjustment 1: the lead-in and follow-through may leave the target volume by 10 cm** (`volumeMargin`)

- Why it was needed: the official delta sampler clamps goals onto the faces of the target volume, so many strike points
  sit right on its boundary. The lead-in (12 cm back) or the follow-through (8 cm forward) then leaves the volume. In
  the CPU test, strike points were drawn uniformly inside the volume and 63% were feasible; in actual training only
  30%–60% were.
- Why it is sound: the target volume is only where official goals are sampled, not a limit of the arm's reach, and
  10 cm beyond it is still within reach in front of the robot. The strike point itself is still kept inside the volume,
  and the check that the head stays above the table is unchanged.

**Adjustment 2: start speed range raised from 0.05–0.15 m/s to 0.15–0.35 m/s** (still ending at 0.3–0.6)

- Why it was needed: I had worried that the arm would be too slow, but the opposite was true. The released policy
  already moves the head at about 0.4 m/s at the attempt (`head_speed_on_vel_goals` averaged 0.29 m/s), 4–5× the
  original goal speeds. With σ = 1 that gives q_v = exp(−4) ≈ 0.02–0.1, which is almost no gradient.
- Effect: starting near the policy's natural speed puts |dv|/|v_g| at about 0.5–1.5 at the start of the curriculum,
  so q_v is 0.2–0.6, a much stronger signal.
- The arm-speed multiplier stays as it was (1.5 → 6). If `speed_ratio` falls well below 1 once the level rises in the
  main run, the multiplier will be raised.

**New metric `vel/fd_vs_analytic_rel`**: at the attempt, the difference between the finite-difference velocity and the
analytic estimate (v_obj + ω × r), divided by |v_g|. A large value means PhysX's root velocity is not the origin's
velocity (but the center of mass's), which is the reason for the finite difference in 3.5. It is a cross-check only
and plays no part in training.

**Speed**: the smoke test ran at about 9.3k fps total on a MIG slice.

**Second smoke test** (`12_vel_smoke2`: after the adjustments, otherwise the same settings):

| Metric | First | Second |
|---|---|---|
| infeasible_frac | 0.42–0.69 | **0.00–0.05** |
| speed_ratio | 3.4–5.3 | **1.4–2.0** |
| q_v | 0.05–0.15 | **0.34–0.46** |
| Velocity success rate (eps_v = 0.6) | 0–0.05 | **0.14–0.30** |
| Static success rate | 0.86–0.95 | 0.82–0.99 (block count 2315/2580 = 0.90) |
| fd_vs_analytic_rel | — | 0.34–0.60 |
| fps total (MIG) | 9.3k | 9.3k (zero-init check: 9.4k, so the new code does not slow training down) |

- Both adjustments worked as intended: almost all velocity goals are feasible, and the velocity reward now carries a
  clear signal.
- Curriculum block: velocity success 511/2060 = 0.25, below the 0.5 threshold, so the level stayed at 0. That is
  expected within 150 epochs; the policy has to learn it in the main run.
- `fd_vs_analytic_rel` is about 0.45: the two velocity estimates differ by about 0.45 × |v_g| (about 0.1 m/s). This is
  consistent with the root linear velocity being the center-of-mass velocity rather than the origin's: when the tool
  rotates, ω × r_com is about that size. Measuring at the head by finite difference is therefore necessary.

---

## 9. Main run v1 results (`20_vel_ft_v1`)

Setup: full A100, 12288 envs, 6000 epochs (about 1.18 billion frames), 4 h 28 min (about 73k fps on average, about
18 GB of 40 GB GPU memory). It ended normally (`MAX EPOCHS NUM!`). Final checkpoint:
`runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth`.

**Velocity success rate per curriculum block** (each block about 2300 finished velocity goals; 1995 blocks in total):

| Block | 1 | 101 | 301 | 501 | 801 | 1001 | 1301 | 1601 | 1901 | Last (1995) |
|---|---|---|---|---|---|---|---|---|---|---|
| Velocity success | 0.18 | 0.28 | 0.32 | 0.35 | 0.40 | 0.39 | 0.40 | 0.42 | 0.44 | **0.45** |
| Static success | 0.85 | 0.91 | 0.89 | 0.88 | 0.88 | 0.88 | 0.90 | 0.88 | 0.89 | **0.89** |

**Attempt metrics at the end of training** (last few print windows):

| Metric | Value | Reading |
|---|---|---|
| level | 0.00 (never rose) | Going up needs block success ≥ 0.5; it ended at 0.45 |
| attempt_rate | 0.90–0.92 | Most velocity goals reach the strike |
| q_v | 0.53–0.54 | 0.34–0.46 in the smoke test |
| \|dv\|/\|v_g\| | 0.69–0.73 | Relative velocity error |
| speed_ratio | 1.17–1.22 | Speed about 20% too high |
| cos_dir | 0.83–0.84 | About 33° off in direction; the main source of error |
| head_err_at_attempt | 5.0 cm | Unchanged throughout |
| infeasible_frac | 0.02–0.03 | |
| fd_vs_analytic_rel | 0.36–0.39 | |

**Conclusions**

1. **No forgetting**: static-goal success stayed at 0.88–0.90 throughout, the same as in the zero-init check (0.887).
   Keeping 50% static goals and a small learning rate works.
2. **Velocity control is being learned, but slowly**: block success rose from 0.18 to 0.45, but only by about 0.01 per
   100 blocks in the second half. It did not cross 0.5 in this run, so the curriculum stayed at level 0 (σ = 1,
   epsKp = 6 cm, cone 30°, speed 0.15–0.35 m/s, arm ×1.5).
3. **The error is mainly direction, not magnitude**: the speed is about 20% too high, but the direction is about 33° off,
   so most of |dv|/|v_g| ≈ 0.7 is perpendicular to d. My reading:
   - the lead-in only requires 3 cm, and the attempt fires 6 cm before the strike;
   - the released policy has learned to head straight for the goal center, so lateral offset turns into direction
     error;
   - the velocity reward is paid only once, at the attempt, which is too sparse to teach the policy to line up
     laterally in advance.
4. **Difference from Leo**: Leo's reward also settles velocity only at the attempt, but he first initialized with BC
   (DAgger) from an oracle; here there is only PPO.

**Candidate changes for v2** (not decided yet):
- a per-step velocity-tracking reward in the strike stage;
- lead-in tightened to 2 cm;
- two new diagnostics at the attempt: lateral offset and distance along d;
- 24576 envs;
- continue from v1's final checkpoint.

---

## 10. Changes in v2b (smoke-tested only, no main run)

> This section is the v2b design. The smoke test showed that removing the lead-in badly breaks the velocity direction, so the main run uses v2 instead (lead-in restored, the other changes kept); see section 11.

v2b continues from v1's final checkpoint. All changes below live in `velocity.yaml`. Setting them back to the v1 values
restores v1's behaviour: `useLeadIn: True`, `denseVelWeight: 0`, epsKp end 0.03, epsVFrac and σ end 0.25. Section 3
describes v1; where it differs from this section, this section applies.

### 10.1 Leo's feedback adopted: curriculum end values

| Parameter | v1 end | v2 end | Source |
|---|---|---|---|
| epsKp (attempt threshold) | 3 cm | **1 cm** | The value Leo actually used (his code defaults were not updated) |
| epsVFrac (velocity success threshold) | 0.25 | **0.15** | Same |
| σ (reward width) | 0.25 | **0.15** | Matches the epsVFrac end value: Leo's code comment says σ equals eps_v at level 1. Right at the success threshold the reward is exp(−1) ≈ 0.37 × 1000 |

- These only affect the later curriculum (at level 0, σ is still 1.0). v1 never left level 0, so they are unrelated to v1's results.
- Risk: at 0.6 m/s the head moves 1 cm per control step, about the size of the 1 cm threshold, so it may step over the
  attempt region. Once the level rises, watch whether `attempt_rate` drops.

### 10.2 No lead-in waypoint (`useLeadIn: False`, Leo's suggestion)

- **Leo's reasoning**: the lead-in was a patch for training from scratch. Fine-tuning a policy that can already reach
  may not need it.
- **Behaviour now**: a velocity goal starts directly as the strike pose, and the policy chooses its own run-up.
- **The feasibility check stays**: 12 cm behind and 8 cm past the strike must still be feasible, and the head must stay
  above the table. The run-up room is still there; the policy is just no longer required to reach that point first.
- **How this relates to v1's results**:
  - v1's main error was direction (about 33°). One possible cause I suggested was lateral offset from the lead-in's
    3 cm tolerance; the new diagnostics (10.4) test this directly.
  - On the other hand, without a lead-in the policy may have to loop around from in front of the goal, which could
    make the direction error larger. Answering this is one aim of v2b.
- The critic's 2-dim phase input is kept (it always reads strike), so the network is unchanged and v1's weights load
  directly.

### 10.3 New: per-step velocity tracking in the strike stage (`denseVelWeight: 3`, cap `denseVelBudgetFrac: 0.1`)

- **What**: each strike step before the attempt pays 3 × q_v(t), with the same formula and the same σ as the attempt
  reward. The total per goal is capped at 0.1 × 1000 = 100, i.e. 10% of the attempt bonus.
- **Why**: in v1 the velocity reward came only once, at the attempt. Block success then rose by only about 0.01 per
  100 blocks in the second half, and the direction error stayed large. A dense term gives feedback on direction and
  speed along the whole approach.
- **Why the cap**: without it, the policy could avoid the attempt and keep moving along d to farm per-step reward
  (each goal's timer allows 600 steps, and 600 × 3 = 1800 is more than the attempt bonus). With a cap of 100, the
  attempt bonus remains the main reward.
- This term is not part of Leo's design; it is new in v2b.
- v2b changes 10.2 and 10.3 at the same time. If the two effects need to be separated, a "lead-in removed only" run
  (v2a: `denseVelWeight=0`) can be added.

### 10.4 New diagnostics

| Metric | Meaning | Purpose |
|---|---|---|
| `vel/lateral_at_attempt` | Head offset from the goal head center perpendicular to d, at the attempt | Test whether lateral offset causes the direction error |
| `vel/along_at_attempt` | Offset along d at the attempt (negative: the goal not reached yet) | How early the attempt fires |
| `vel/v_par_rel` | Velocity component along d / \|v_g\| | How well the speed matches |
| `vel/v_perp_rel` | Velocity component perpendicular to d / \|v_g\| | Size of the direction error |
| `bonus/dense_per_strike_step` | Average dense reward per strike step | Actual size of the dense reward |

### 10.5 Training setup

| Item | v1 | v2b | Why |
|---|---|---|---|
| Initial weights | Released checkpoint (zero-widened) | v1 final checkpoint `last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth` | v1 learned some velocity control and kept its static skills |
| Envs | 12288 (6 × 2048) | **24576 (6 × 4096, as in the official setup)** | v1 used only about 18 GB of GPU memory; each SAPG block is back to the official size |
| Epochs | 6000 | 3500 | Each epoch now has twice the data: 3500 epochs ≈ 1.4 billion frames, about 4 h at an estimated 100k fps |
| Everything else | lr 5e-5, critic warmup 20 epochs, successTolerance 0.01 | Same | |

**Running it**
```bash
git pull
python finetune_velocity/tests/test_cpu.py
# Smoke test on a MIG slice first (about 7 minutes):
sbatch --export=ALL,NAME=13_vel_smoke_v2b,CKPT=runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# Then the main run:
# (v2b never got a main run; the main run is 4_train_v2_a100.sbatch, section 11)
```

---

## 11. v2b smoke test results, and the final v2 setup (`31_vel_ft_v2`)

**v2b smoke test** (`13_vel_smoke_v2b`: MIG, 768 envs, 150 epochs, from the v1 final checkpoint, no lead-in, dense
reward on). The same v1 policy with and without the lead-in:

| Metric | End of v1 (with lead-in) | v2b smoke (no lead-in) |
|---|---|---|
| Velocity success | 0.45 | **0.03–0.08** |
| cos_dir | 0.83 (about 33° off) | **0.04–0.21 (about 80°–88° off)** |
| q_v | 0.53 | 0.25–0.29 |
| v_par_rel / v_perp_rel | — | 0.08–0.25 / **0.92–1.12** |
| lateral / along (at the attempt) | — | 3.3–3.8 cm / −0.2 to −0.4 cm |
| speed_ratio | 1.2 | 1.1–1.4 |
| Static success | 0.89 | 0.83–0.91 |
| dense/step | — | 0.69–0.78 |

**Reading**

- **What happens**: the tool slides into the goal region from the side.
  - The velocity is almost entirely perpendicular to d (`v_perp ≈ 1`, `v_par ≈ 0.1`).
  - The attempt fires just as the tool is level with the goal along d (`along ≈ 0`), with about 3.7 cm of lateral
    offset.
- **Why**: without a lead-in, the policy goes straight from the previous goal to the strike point, and that path's
  direction has nothing to do with d. The v1 policy's 0.45 relied on the lead-in bringing it behind the strike along d.
- **Learning a run-up alone is hard**: going behind first and then accelerating means moving away from the goal first,
  which is a hard exploration problem. There was no sign of it within 150 epochs.
- **Conclusion**: for **fine-tuning**, the lead-in is not just a patch for training from scratch; it is what sets the
  approach direction. Leo's judgment came from training from scratch, and this comparison can go back to him.

**Final v2 setup** (main run `31_vel_ft_v2`)

| Item | v1 | v2 |
|---|---|---|
| Lead-in | Yes (12 cm, reached within 3 cm) | **Yes** (same as v1) |
| Dense velocity reward | None | **3 × q_v per step, at most 100 per goal** (10.3) |
| epsKp end | 3 cm | **1 cm** (Leo) |
| epsVFrac end | 0.25 | **0.15** (Leo) |
| σ end | 0.25 | **0.15** (same as epsVFrac) |
| New diagnostics | None | **lateral / along / v_par / v_perp / dense** (10.4) |
| Initial weights | Released checkpoint | **v1 final checkpoint** |
| Envs | 12288 | **24576** |
| Epochs | 6000 | 3500 |

At the start of the curriculum (level 0), the only behavioural difference between v2 and v1 is the dense reward, so
v2's results can be attributed to it directly. The three end values only matter once the level rises.

**v2 smoke test** (`14_vel_smoke_v2`: MIG, 768 envs, 150 epochs, from the v1 final checkpoint), last 5 print windows:

| Metric | Value |
|---|---|
| Velocity success | 0.34–0.61 (each window covers only 16 steps, so it is noisy) |
| q_v | 0.51–0.59 |
| cos_dir | 0.81–0.90 |
| v_par_rel / v_perp_rel | 0.94–1.24 / 0.41–0.55 |
| lateral / along (at the attempt) | 1.4–2.0 cm / −4.0 to −4.7 cm |
| Static success | 0.84–0.93 |
| dense/step | 1.20–1.36 |

- **Back to v1's level**: with the lead-in restored, the metrics return to where v1 ended (cos about 0.83, success
  about 0.45), and the dense reward is being paid normally.
- **Where the direction error comes from** (first evidence from the new diagnostics):
  - The attempt fires about 4.4 cm before the goal along d, with about 1.7 cm of lateral offset.
  - If the policy is converging on the goal center at that point, its direction is off by atan(1.7/4.4) ≈ 21°. That
    explains most of v_perp/v_par ≈ 0.5 (about 27°).
  - The rest may come from velocity due to tool rotation (`fd_vs_analytic_rel` about 0.4).
- **Prediction**: as the curriculum tightens epsKp from 6 cm to 1 cm, the attempt moves closer to the goal, so the
  direction error from lateral convergence should shrink, while lateral alignment becomes more demanding.

**A direction to try later** (to meet Leo's goal of dropping the lead-in):
- No explicit intermediate goal: draw d first, then place the strike point 10–15 cm ahead of the previous goal along d.
  The tool then already starts behind the strike, and a straight approach has the right direction.
- The cost: the tool is still rotating during the approach, which adds rotational velocity at the head.

**Running it**
```bash
git pull
# Smoke test (MIG, about 7 minutes)
sbatch --export=ALL,NAME=14_vel_smoke_v2,CKPT=runs/20_vel_ft_v1/nn/last_20_vel_ft_v1_ep_6000_rew__8364.4_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# If it looks right:
sbatch finetune_velocity/slurm/4_train_v2_a100.sbatch
```

---

## 12. Main run v2 results (`31_vel_ft_v2`)

Setup: full A100, 24576 envs, from the v1 final checkpoint, 3500 epochs (about 1.4 billion frames), 4 h 21 min, ended
normally.
- Average 97.6k fps.
- Peak GPU memory 26.4 GB of 40 GB; the linear extrapolation before training estimated about 30 GB.
- Final checkpoint: `runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth`.

**Curriculum**: 1736 blocks in total (each about 3000–3500 finished velocity goals), two level-ups, no level-down:

| When | Block success | Event |
|---|---|---|
| Block 1 | 1571/3048 = 0.515 | Up to level 0.05 (skill inherited from v1, plus the dense reward) |
| Blocks 51–1201 | 0.41–0.49, mostly 0.45–0.47 | Stays at 0.05 |
| Around block 1220 | 1763/3511 = 0.502 | Up to level 0.10 |
| Blocks 1251–1736 | 0.44–0.48 | Stays at 0.10 until the end |

**Metrics at the end of training.** At level 0.10 the parameters are σ ≈ 0.92, epsVFrac ≈ 0.555, epsKp ≈ 5.5 cm,
cone 45°, speed 0.165–0.375 m/s and arm ×1.95.

| Metric | End of v1 (level 0) | End of v2 (level 0.10) |
|---|---|---|
| Velocity success | 0.45 | 0.45–0.48 |
| q_v | 0.53 | 0.53–0.54 |
| \|dv\|/\|v_g\| | 0.70 | 0.64–0.66 |
| speed_ratio | 1.2 | 1.11–1.15 |
| cos_dir | 0.83 | 0.84 |
| v_par_rel / v_perp_rel | — | 0.95–0.99 / 0.43–0.44 |
| lateral / along (at the attempt) | — | 1.7 cm / −3.9 to −4.0 cm |
| head_err_at_attempt | 5.0 cm | 4.5 cm |
| Static success | 0.89 | **0.91** |
| dense/step | — | 1.28–1.29 |

**Conclusions**

1. **No forgetting; static skill slightly better**: static success 0.90–0.92, above v1's 0.89.
2. **Speed magnitude is essentially learned**: the component along d is v_par ≈ 0.97 |v_g|, and the speed ratio fell
   from 1.2 to about 1.13.
3. **The direction error barely improved and is the main bottleneck**:
   - cos went from 0.83 to only 0.84, and the perpendicular component v_perp is about 0.44 |v_g| (about 24°).
   - At level 0.10 the success threshold is |dv| < 0.555 |v_g|, and the perpendicular component alone uses up most of
     that margin. Success is therefore stuck at about 0.46.
   - The two level-ups came mostly from block-to-block noise: both blocks were only at 0.50–0.52.
4. **The source of the direction error is now essentially pinned down**:
   - At the attempt the head is about 1.7 cm off the strike line laterally and still about 3.9 cm short along d.
   - If the policy is converging on the goal point at that moment, its direction is off by
     atan(1.7 / 3.9) ≈ 23.6°. With speed_ratio 1.13 this gives v_perp ≈ 1.13 × sin(23.6°) ≈ 0.45 |v_g|, almost
     exactly the observed 0.43–0.44.
   - In other words, **the policy does not move along the strike line; in the last few centimeters it corrects its
     lateral offset toward the goal point, and that correction is the direction error.**
5. **The dense reward helped only a little**: it made the speed magnitude more accurate, but the per-step q_v is
   driven mostly by the size of the error and gives little guidance toward approaching along the line.
6. **More training alone will not fix this**: at this pace, completing all 20 curriculum levels is not realistic. The
   design needs to target lateral alignment instead (section 13, to be decided).

---

## 13. Diagnosis before v3: where does the lateral offset come from?

**Question**: in v2 the head is about 1.7 cm off the strike line at the attempt, which explains almost all of the
direction error (section 12). There are two candidate changes for v3:
- **A**: tighten the lead-in tolerance from 3 cm to 1.5 cm;
- **B**: add shaping for moving along the line during the strike stage.

A alone is enough only if **the lateral offset at the attempt is mostly inherited from the moment the lead-in is
reached**.
- Why this is plausible: the lead-in only requires 3 cm and no hold. The policy arrives from the previous goal,
  carrying sideways velocity unrelated to d, and then has only 12 cm of run-up.
- But the offset could also arise during the run-up, e.g. from tool rotation, or from overshooting after passing
  through the lead-in. Then A would not help much, and B is needed.

**New diagnostics**, measured at the step the lead-in is reached, relative to the strike line (through the head center
at the strike pose, along d):

| Metric | Meaning |
|---|---|
| `vel/lateral_at_leadin` | Head distance from the strike line |
| `vel/along_at_leadin` | Offset along d (ideally about −12 cm) |
| `vel/v_par_rel_at_leadin` / `vel/v_perp_rel_at_leadin` | Velocity along / perpendicular to d, divided by \|v_g\| |

**How to decide**: run a MIG smoke test from the v2 final policy, with unchanged training settings and the curriculum
starting at level 0.10.
- **Lateral offset at the attempt ≲ at the lead-in**: the offset is inherited, so v3 uses A.
- **Clearly larger at the attempt**: the offset arises during the run-up, so v3 uses B (or A+B).
- Also look at the perpendicular velocity at the lead-in: if it is large, the policy is cutting through the lead-in at
  an angle.

```bash
sbatch --export=ALL,NAME=15_vel_smoke_diag,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth,EXTRA=task.env.velocity.curriculum.initLevel=0.1 \
    finetune_velocity/slurm/2_smoke_mig.sbatch
```

**Diagnosis results** (`15_vel_smoke_diag`: MIG, 768 envs, 150 epochs, from the v2 final policy, level 0.15, last 5
print windows):

| | When the lead-in is reached | At the attempt |
|---|---|---|
| Lateral distance | 1.5–1.7 cm | 1.7–2.1 cm |
| Position along d | −10.9 to −11.1 cm | −3.1 to −3.7 cm |
| Velocity along d, v_par / \|v_g\| | **−0.26 to −0.37** | 0.90–1.09 |
| Perpendicular velocity, v_perp / \|v_g\| | **0.55–0.72** | 0.40–0.55 |

The other metrics are close to the end of v2: velocity success 0.24–0.51, cos 0.72–0.87, static success 0.87–0.95.

**Reading**

1. **Lateral position is not the problem**: the lateral offset is already only about 1.6 cm when the lead-in is
   reached, and about 1.9 cm at the attempt, almost unchanged. Tightening the lead-in tolerance from 3 cm to 1.5 cm
   (the original option A) would therefore do almost nothing for the lateral position.
2. **The problem is the velocity when the lead-in is reached**:
   - The velocity along d is **negative** (about −0.3 |v_g|): the tool arrives at the lead-in moving **backwards**,
     coming back from the strike side.
   - On top of that there is about 0.6 |v_g| of sideways velocity.
   - Why: the previous goal is near the strike point (delta sampling keeps it ≤ 10 cm away), while the lead-in is 12 cm
     behind the strike, so the policy has to move along −d to reach it. With no hold, the goal switches to the strike
     the moment the tool enters the 3 cm region.
3. **What this does to the run-up**: within the 12 cm run-up, the policy first has to cancel the backward and sideways
   velocity, then accelerate along d. The size of the lateral offset barely changes, but the sideways velocity persists
   the whole time: the head keeps crossing from one side of the line to the other, and at the attempt there is still
   about 0.46 |v_g| of perpendicular velocity.
4. **Conclusion**: the root cause of the direction error is the wrong motion state at the start of the run-up, not an
   inaccurate start position.
   - The original option A does not address it.
   - B (shaping for moving along the line) would only address it indirectly.

---

## 14. Next design: smooth trajectory goals with velocities (in progress, branch `trajectory-goals`)

**Why the design changes**: the diagnosis in section 13 showed that the direction error comes from a **dynamically
inconsistent goal sequence**: the policy entered the run-up moving backwards and sideways. Another fix would be to
make the lead-in a static goal (stop, then strike). But that only trains stop-then-strike single impacts and does
nothing for long-horizon tasks such as wiping, sweeping and chained motions, which runs against the project's aim of
general velocity-conditioned tool use. (Leo has been asked for his view.)

### 14.1 Decisions made

| Decision | What | Why |
|---|---|---|
| Goal form | A sequence of waypoints, each with a pose and a head velocity. Zero-velocity waypoints are official static goals (1.5 cm, hold 10 steps) | Static goals, single strikes, sweeps and wipes are all special cases of one framework. The previous waypoint is always behind the current one, with its velocity pointing at it, so there is no more backing into the run-up |
| Goal sequence | Pick up the tool, then a series of blocks. **40%** are static blocks (an official delta goal). A motion block is: set pose (static) → moving waypoints → end stop (static) | Keeps the official "reach and hold" structure, to prevent forgetting |
| Advancing | **Event-driven**: a waypoint counts as passed when it is reached (keypoint distance ≤ eps_kp) **or crossed** (its normal plane). Straying more than about 15 cm abandons the block and jumps to its end stop | Consistent with SimToolReal. With the "crossed" condition, a near miss does not force the policy to turn back |
| Lookahead | The **next** waypoint is added to the observation (relative keypoints + velocity, 15 dims, zero-initialized) | Waypoints switch every few steps and observations are delayed by up to 3 steps, so the policy needs to see the next waypoint in advance |
| Reward | Static waypoints: the official reward. Moving waypoints: B × q_pos × q_v when passed, about 1000 in total per block. **The dense velocity reward from v2 is dropped** | Per-waypoint rewards are already dense; the total does not depend on block length |
| Training | **Fine-tune** SimToolReal, not from scratch | Grasping, holding and robustness are already learned; compute and time are limited; the comparison is cleaner |
| Initial model | **Pending** the DexToolBench evaluation of v2 | v2 if it shows no forgetting, otherwise the released model |

### 14.2 Trajectory sampler (`isaacgymenvs/tasks/simtoolreal/trajectory_goals.py`, pure torch)

- **The path is defined at the head center**, built from 1..n segments joined with continuous tangents. Two kinds of
  segment:
  - **bend segments**: cubic Bezier curves, with the orientation slerped toward a random rotation;
  - **arc segments**: rigid rotation about a wrist-like pivot. The head sweeps a circular arc, so the motion is
    rotation-dominated (hammer swings, spatula flips).
- **Speed profile**: a smooth quintic ramp up from rest, a plateau, and a smooth ramp back down to rest.
  - The ramp fractions are random; short ramp-downs look like strikes.
  - The peak speed is capped by the acceleration limit (3 m/s²).
  - Each waypoint's goal velocity is the path tangent times the speed there, so the sequence is dynamically
    consistent by construction.
- Waypoints are about 3 cm apart (one every ~4 control steps at 0.5 m/s). The feasibility check is the same as in
  v1/v2, applied along the whole path.
- Curriculum (level 0 → 1):

  | Parameter | Level 0 | Level 1 |
  |---|---|---|
  | Peak speed limit | 0.35 m/s | 0.6 m/s |
  | Bend | 0° | 90° |
  | Rotation per segment | 0° | 150° |
  | Arc share (max swept angle) | 0 (0°) | 40% (180°) |
  | Segments per block | 1 | 1–6 |
  | Start-direction cone | 30° | 180° |

  25% of blocks are downward strikes.
- CPU tests: `finetune_velocity/tests/test_trajectories.py`. They check:
  - speed limits, rest at the end, the acceleration limit;
  - waypoint spacing, and velocity along the tangent;
  - pose consistency and feasibility;
  - that level 0 is straight and does not rotate.

### 14.3 Coverage check against DexToolBench (`finetune_velocity/tools/compare_dextoolbench.py`)

DexToolBench trajectories have poses but no timestamps, so only the geometry can be compared. **Principle:
DexToolBench is a floor for coverage, not the training target.** The sampler's ranges should contain it with room to
spare, so that the policy does not work only on these 24 tasks.

| Metric | DexToolBench (24 tasks) | Sampler, level 1 |
|---|---|---|
| Orientation change per cm of head travel, median / 90th pct | 3.4 / 15.9 °/cm | 3.8 / 7.0 °/cm |
| Turning angle per 3 cm, median / 90th pct | 17° / 129° | 12° / 34° |
| Head path / handle path, median / 90th pct | 1.03 / 1.52 | 1.08 / 1.76 |
| Length of one continuous motion, median / max | 0.79 / 1.41 m | 0.29 / 1.49 m |

Figures: `finetune_velocity/figures/geometry_vs_dextoolbench.png`, and sample blocks in
`finetune_velocity/figures/trajectory_chunks.png` (`finetune_velocity/tools/plot_trajectories.py`).

**Known gaps and limitations**

1. **Turns sharper than 90° (reversals)**: physically these require a stop, so they are designed as
   "stop → next block" rather than within one block. This is also why a single block is shorter than a whole
   DexToolBench task.
2. **Rotation in place** (screwdriver spin; it accounts for most of the 15.9 °/cm at the 90th percentile): the head's
   linear velocity is about zero, which the "head linear velocity" interface cannot express. This needs an
   angular-velocity goal later.
3. **Speed magnitude** has no real data to calibrate against; it uses Leo's 0.3–0.6 m/s. At level 1 the acceleration
   limit and path length bring the mean peak to about 0.37 m/s, with the 90th percentile at about 0.5 m/s.
4. The tool never touches anything during training; whether velocity conditioning helps apply force can only be shown
   by evaluating contact tasks.
5. Calibrating the geometry on DexToolBench and also evaluating static tasks on it is a mild leak. Conclusions about
   generalization should rest on tasks that were not used for calibration (e.g. Leo's plate / nail / sweep).

### 14.4 Next

1. Integrate into the env:
   - a waypoint queue;
   - event-driven advancing, including the "crossed" check and the abandon rule;
   - the reward, the lookahead observation and phase information for the critic;
   - diagnostics and the curriculum.
2. Make the widening and launch scripts support any old observation size (the start may be v2 at 149 dims or the
   released model at 140).
3. Decide the initial model, then MIG smoke test → A100 main run.
4. Later: a separate test trajectory set (four typical motion types, plus stress tests beyond the training ranges).

---

## 15. Environment implementation of trajectory goals (`SimToolRealTrajectory`)

| File | Content |
|---|---|
| `isaacgymenvs/tasks/simtoolreal/trajectory_env.py` | New task. It subclasses `SimToolRealVelocity` (keeping head velocity, velocity obs, the arm-speed multiplier, the curriculum class and the obs hooks) and replaces the goal logic |
| `isaacgymenvs/tasks/simtoolreal/trajectory_goals.py` | The sampler (section 14), plus `waypoint_pass`, a pure function that decides whether a waypoint is passed (CPU-tested) |
| `finetune_velocity/trajectory.yaml` | All parameters and curriculum ranges |
| `finetune_velocity/launch_from_pretrained.py` | New `--task trajectory`. Checkpoint widening is now generic: it adds whatever inputs the checkpoint lacks for the task (released 140/162 → 164/189, or v2's 149/173 → 164/189) |
| `finetune_velocity/slurm/6_train_traj_a100.sbatch` | Main run. The smoke test is `2_smoke_mig.sbatch` with `TASK=trajectory` |

**Goal phases** (`phase`): PLAIN (static block), SET (set pose, static), MOVE (moving waypoint), END (end stop,
static).
- PLAIN, SET and END use the official hold rule. Only these count toward `successes`, so the official "at most 50
  goals per episode" keeps its meaning.
- A MOVE waypoint that is passed (reached or crossed) pays B × q_pos × q_v, with B = 1000 / the block's number of
  moving waypoints.
- Straying more than 15 cm abandons the block and jumps to END.
- The per-goal timer (600 steps) restarts whenever the goal advances.

**New observations**
- `goal_lookahead` (15 dims, policy and critic): the next waypoint's keypoints relative to the tool's current
  keypoints (12), plus the next waypoint's velocity divided by 0.5 m/s (3). In SET, the next waypoint is the first
  moving one; on a static goal it is the current goal itself.
- `traj_progress` (1 dim, critic only): the fraction of the block's moving waypoints still ahead.
- `velocity_phase` keeps v2's 2 dims, now meaning (0, on a moving waypoint).

**Curriculum**: decided on moving-waypoint success: position within eps_kp and velocity error
< eps_v × max(|v_g|, 0.1), at least 4096 samples per block. The static guard is unchanged.

**Logs**: the `[trajectory] step ...` line, and `traj/*` in TensorBoard:
- waypoint success rate, share reached, abandon rate;
- q_pos, q_v, v_par, v_perp, lateral offset;
- head speed vs goal speed;
- blocks completed and failed, infeasible share, share of steps spent moving.

**Running it**
```bash
# smoke test (MIG): starting from v2 or from the released model both work
sbatch --export=ALL,TASK=trajectory,NAME=16_traj_smoke,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
# main run (A100); CKPT depends on the initial-model decision
sbatch --export=ALL,NAME=40_traj_v1,CKPT=<checkpoint> finetune_velocity/slurm/6_train_traj_a100.sbatch
```

## 16. Trajectory smoke test 1 (`16_traj_smoke`, job 24298137) and two fixes

The smoke run (MIG, starting from v2's final checkpoint) finished without errors, so the whole pipeline works in
Isaac Gym: widened checkpoint, new observations, phases, waypoint passing, curriculum and logs.

**What looked right**
- Static success rate 0.91–0.95: the hold goals did not degrade.
- Abandon rate 0–0.02, and far more blocks completed than failed.
- Mean head speed on moving waypoints (0.20–0.23 m/s) matches the mean goal speed (0.22–0.23 m/s).

**Problem 1: waypoints advanced too early.**
- 98–100% of passes were triggered by the "reached" condition, and at that moment the head was still about 4.4 cm
  short of the waypoint (`along −4.4 cm`, keypoint distance 5.1 cm).
- Cause: "reached" used the curriculum tolerance eps_kp, which is 6 cm at level 0, while waypoints are only 3 cm
  apart. With a tolerance larger than the spacing, the tool can lag one or two waypoints behind and still "reach"
  them. The goal then moves on, and the reward pays for lagging.
- Fix: the advance rule and the success rule are now separate.
  - The goal advances when the head crosses the waypoint's normal plane, or when the keypoint distance is at most
    `reachDist` = 1.5 cm. 1.5 cm is half the spacing, so the goal can never move on while the tool is a whole
    waypoint behind.
  - The curriculum tolerance eps_kp (6 cm → 1 cm) is used only to decide whether a pass counts as a success (position
    within eps_kp and velocity error < eps_v × max(|v_g|, 0.1)). It no longer decides when the goal advances.
  - The reward at a pass is unchanged (B × q_pos × q_v). Because passes now happen closer to the waypoint, q_pos is
    computed at a more meaningful point.

**Problem 2: too little time on moving waypoints (5–8% of steps).**
- Most time went to static holds. Every motion block needs two "move there and hold" goals (the set pose before and
  the end stop after), and 40% of blocks are static blocks anyway. The velocity-tracking signal was diluted.
- Fix: **chained blocks.** When a block's end stop is held, then with probability `chainProb` = 0.5 the next motion
  block starts right there: the goal goes straight to its first moving waypoint, with no new set pose.
  - The end stop is already a state at rest, so it is a valid start for the next block. This saves one move and one
    hold per chained block.
  - It also produces "stop → move → stop → move" sequences, which is what long-horizon tool use looks like (several
    strokes in a row, sweeping back and forth).
  - Cost: a chained block cannot be a turned-down strike, because that needs the tool orientation to be turned first,
    which would need a hold. Chained blocks therefore use `down_frac` = 0. Downward strikes still come from blocks that
    start at a fresh set pose.
  - The other 50% of end stops, and all PLAIN goals, take the official path as before: a new delta goal, which may
    become a new block's set pose.
  - The new stat `traj/chained_frac` (and "chained" in the `[trajectory]` line) is the share of started blocks that
    were chained; it should be about 0.5 × the share of blocks that reach their end stop.

**Expected in smoke test 2**
- The share of passes by "reached" drops a lot (most passes become crossings), and `along` and the keypoint distance
  at a pass get much smaller.
- The share of steps on moving waypoints rises.
- `chained` is about 0.5.
- Static success should stay around 0.9.

```bash
sbatch --export=ALL,TASK=trajectory,NAME=17_traj_smoke2,CKPT=runs/31_vel_ft_v2/nn/last_31_vel_ft_v2_ep_3500_rew__10311.79_.pth \
    finetune_velocity/slurm/2_smoke_mig.sbatch
```

**Smoke test 2 results (`17_traj_smoke2`, job 24298309, 150 epochs, level 0).** Both fixes work as intended.

| | smoke 1 | smoke 2 |
|---|---|---|
| passes by "reached" | 0.98–1.00 | 0.44–0.57 (the rest are crossings) |
| steps on moving waypoints | 0.05–0.08 | 0.16–0.19 |
| chained share of started blocks | – | 0.24 → 0.47 (rises as blocks reach their end stop) |
| static success | 0.91–0.95 | 0.90–0.95 |
| abandon rate | 0–0.02 | 0–0.01 |
| head / goal speed (m/s) | 0.20–0.23 / 0.22–0.23 | 0.16–0.18 / 0.20–0.22 |

- Waypoint success is about 0.40 (q_pos 0.67, q_v 0.49), and the curriculum stays at level 0 (1713/4181 < 0.5).
  Velocity tracking is the weak part: |dv|/|v_g| ≈ 0.84, v_par ≈ 0.87, v_perp ≈ 0.55, lateral offset only about
  1.1 cm. So the head stays on the path but its velocity direction wobbles. The goal now really moves on only when
  the tool gets there, so the head lags the goal speed by about 20%. This is what the main run has to learn; 150
  epochs are not enough to judge learning trends.
- About 23–32% of sampled blocks are infeasible even at level 0 (these fall back to plain static goals, so the
  effective motion-block share is about 0.6 × 0.72 ≈ 0.43). This is a cost, not a bug; if needed, raise `tries`.

**Changes after smoke test 2 (config only).**
- `chainProb` 0.5 → 0.75: chains average 4 blocks instead of 2, which saves more "go to a new set pose and hold"
  goals. Expected moving-step share at level 0: about 25–30% instead of 16–19%. It rises further with the curriculum,
  because chunks get longer.
- `tries` 8 → 16: more sampling attempts per block, to lower the 23–32% infeasible share. It only costs a little
  extra work at goal resets. It may help only partly if infeasibility mostly comes from set poses near the edge of the
  volume.
- `downFrac` 0.25 → 0.5: chained blocks never start downward, and with chainProb 0.75 only about 1/4 of blocks start
  from a fresh set pose. Raising downFrac for those keeps downward strikes at about 12% of all blocks, as before.
- The 40% static blocks (`motionBlockProb` 0.6) are kept: holds are the official skill, and keeping them guards
  against forgetting.

## 17. If the main run looks poor: which setting to look at

There are many settings, but they fall into four groups, and they matter in very different ways. The logs are split
so that each failure points to one group, rather than to a blind search over all of them.

| Group | Settings | Role | How sensitive |
|---|---|---|---|
| Task definition | vMax, bendDeg, rotMaxDeg, nSegMax, pArc, arcMaxDeg, volume | *What* the policy should learn. Calibrated against DexToolBench coverage and real tool motions (section 14), not tuned for score | Changing them changes the question; tune only when evaluation shows missing coverage |
| Judging and reward | epsKp, epsV, sigmaPos, sigmaV, passBudget, reachDist, vFloor | How a pass is scored and when the curriculum advances | Most sensitive; first suspect when learning stalls |
| Sampling mix | motionBlockProb, chainProb, downFrac, tries | How often each kind of goal appears | Mainly affects learning speed; within a factor of about 2, every goal type still appears often, so final performance should not depend much on it |
| Optimization | lr, critic warmup, number of envs | Inherited from v1 and v2, which trained stably | Low; change only if training is unstable |

| Symptom in the logs | Likely cause | What to change |
|---|---|---|
| Curriculum stuck at a level, waypoint success flat | Tolerance too strict at that level, or reward too flat | Judging group: look at whether q_pos or q_v is low, then epsKp/sigmaPos or epsV/sigmaV, or a smaller curriculum step |
| Position fine (small lateral, high q_pos) but velocity poor (low q_v, high v_perp) | Velocity term too weak | sigmaV, or the velocity weight in the pass reward |
| Static success falls below about 0.8 | Too much motion, or forgetting | Sampling mix (more static, lower chainProb) or lower lr |
| High abandon rate | Trajectories too hard for the current level | Curriculum ranges or step size |
| High infeasible share | Set poses near the volume edge | tries, volume margin |
| Training metrics good, but poor on held-out test trajectories | Missing coverage, not tuning | Task definition group |
| DexToolBench worse than the released model | Forgetting of the static skill | Sampling mix or lr |

Two things limit the amount of trial and error:
- The project question is whether velocity-conditioned goals help compared with the baseline, evaluated the same way.
  This needs a reasonable, stable setting, not an optimal one.
- Success criteria should be fixed before the main run (waypoint success on a held-out trajectory set at the final
  level, and no DexToolBench drop compared with the released model), so that runs are compared on the same footing.

## 18. DexToolBench: v2 vs the released model (choosing the start model for trajectory training)

24 object/task pairs × 10 episodes each, average share of goals reached. The released model runs with its own config;
v2 runs at a fixed curriculum level of 0.10 (arm speed ×1.95, its operating point at the end of training).

| Category | released | v2 |
|---|---|---|
| hammer | 98.7% | 100.0% |
| spatula | 93.6% | 86.3% |
| eraser | 88.4% | 100.0% |
| screwdriver | 89.2% | 94.0% |
| marker | 100.0% | 95.6% |
| brush | 84.4% | 96.4% |
| **overall** | **92.4%** | **95.4%** |

Largest per-pair changes (released → v2): flat_eraser wipe_c 53.4 → 100, blue_brush sweep_forward 73.8 → 92.4,
blue_brush sweep_right 68.1 → 94.3; drops: flat_spatula flip_over 77.8 → 45.3, staples_marker draw_smile
100 → 82.2.

- No sign of systematic forgetting: overall +3 points, four categories up and two down. With 10 episodes per pair,
  single pairs are noisy, so the two drops are not clearly real.
- Caveat: v2 ran at arm speed ×1.95 and the released model at ×1, so this compares each model at its own operating
  point, not the same policy under the same conditions.
- Decision: trajectory training starts from v2's final checkpoint. It shows no forgetting, already has the velocity
  inputs and the faster arm, and the trajectory smoke tests from it kept static success at 0.90–0.95. The lineage of
  the final model is therefore released → v2 (velocity fine-tune, 3500 epochs) → trajectory fine-tune; a run from the
  released model can be added later as an ablation.

## 19. v3 main run (`40_traj_v1`): settings, status and evaluation plan

**Status:** submitted on the full A100 partition, waiting in the queue.

**Settings**

| | Value |
|---|---|
| Start model | v2 final checkpoint (`31_vel_ft_v2`, epoch 3500); section 18 explains the choice |
| Inputs | widened from 149/173 to 164/189 (policy/critic) with zero weights: `goal_lookahead` (15) and `traj_progress` (1, critic only) |
| Scale | 24576 envs, 3500 epochs, checkpoint every 250 epochs, 8 h limit |
| Optimizer | actor lr 5e-5, critic-only warmup for the first 20 epochs |
| Goal mix | 40% official static blocks; 60% motion blocks (set pose → moving waypoints 3 cm apart → end stop); after an end stop, 75% of blocks chain straight into the next one |
| Trajectories | Bezier bends and wrist-like arcs, continuous tangents, speed profile with an acceleration limit of 3 m/s²; the curriculum widens them from straight and slow (level 0) to up to 6 segments, 90° bends, 180° arcs, 150° rotation, 0.6 m/s (level 1) |
| Waypoint passing | advance on crossing the waypoint's normal plane or within 1.5 cm; reward B × q_pos × q_v at each pass; success = position within epsKp (6 → 1 cm) and velocity error < epsV (60% → 15%) of the goal speed |
| Curriculum | level step 0.05 when moving-waypoint success ≥ 0.5 (down below 0.2), only while static success ≥ 0.5; arm speed ×1.5 → ×6 |
| Full config | `finetune_velocity/trajectory.yaml` |

**What we will check in the training logs:** whether the curriculum level rises; waypoint success, q_v and v_perp
(velocity tracking was the weak part in the smoke tests); static success staying above about 0.8 (no forgetting);
the share of steps on moving waypoints (expected about 25–30% at level 0, rising with the level). Section 17 lists
which setting to look at for which symptom.

**Evaluation plan (being worked out)**
- DexToolBench only measures pose tracking. It checks that nothing was forgotten, but it cannot answer the project
  question. Free-space trajectory tracking is also only a means: tracking a velocity well does not by itself mean
  applying force well.
- The main evaluation should be **contact tasks with measurable physical outcomes**, because a goal velocity is our
  indirect way of controlling force:
  - impact (nailing, striking an object): the impulse delivered depends on the head speed at contact. Measure nail
    depth per strike, or how far a struck object slides;
  - motion against resistance (sweeping, pushing, scraping): keeping the goal speed requires producing enough force,
    while a pose-only policy tends to slow down or stall. Measure how much is swept in, and whether the tool stalls;
  - quasi-static pressing (wiping with pressure) as a control: force there mostly comes from how far the goal is below
    the surface, so we expect little difference.
- The most direct metric is **controllability**: command several strike speeds and check that the outcome (nail depth,
  slide distance) changes monotonically and reliably with them. A pose-only policy cannot do that on command.
- Free-space tracking on fixed held-out trajectories stays as a diagnostic: if the contact tasks fail, it separates
  "cannot track the velocity" from "tracks it, but contact disturbs it".
- Leo's plate / nail / sweep tasks match this plan. If our policy can be evaluated in his environment, we would use
  them, which also allows a direct comparison with his method. Open questions: how the tasks and success criteria are
  defined, and whether an Isaac Gym SimToolReal policy (KUKA + Sharpa hand, 164-dim input) can be run there or the
  tasks need to be rebuilt in Isaac Gym.

**Known risk:** the training contains no contact with external objects; the policy only learns to move the tool at a
velocity in free space. Impact tasks will probably benefit, since the speed just before contact sets the impulse.
Tasks with sustained resistance may not: the policy has never felt resistance and may slow down. If the evaluation
shows this, the next step is to add resisting contact objects to training.

**Deferred: pose-only control run.** If v3 beats the released model on the contact tasks, we will run the same
trajectory training with the velocity inputs zeroed and the velocity term removed from the pass reward (a pose-only
policy given the same training). Only that comparison shows whether the gain comes from the velocity information or
just from training on continuous motion. If v3 shows no gain, this run is not needed, so it waits for the v3 results.

## 20. v3 results, diagnosis, and v3.1

**v3 (`40_traj_v1`, job 24298425): completed 3500 epochs in 4 h 40 min, but did not learn velocity tracking.**

| | v3, from epoch ~250 to the end |
|---|---|
| curriculum level | 0.05 (one step up at the start, then stuck for ~3250 epochs) |
| waypoint success | 0.45–0.46 (threshold to move up: 0.5) |
| q_pos / keypoint distance at a pass | 0.66 / 2.2 cm (tolerance 5.8 cm: position is fine) |
| q_v / \|dv\|/\|v_g\| | 0.50 / 0.81 (velocity tolerance 0.58: velocity is the bottleneck) |
| v_par / v_perp (relative to goal speed) | 1.06 → 1.23 / 0.52–0.55 |
| lateral offset at a pass | 1.2 cm |
| fd_vs_analytic_rel | 0.48 |
| static success | 0.94–0.95 (no forgetting) |
| share of steps on moving waypoints | 0.21 |

Diagnosis:
1. **Jitter, not direction errors.** The sideways velocity is half the goal speed while the sideways *position* offset is
   only 1.2 cm. The one-step finite difference (1/60 s) that v3 used for the head velocity differs from PhysX's rigid-
   body velocity by 48% of the goal speed, about as much as v_perp. For smooth motion the two should differ by only
   ~10–15% (3 m/s² × half a step). The likely cause: millimetre jitter of the held tool at the control rate. 1 mm per
   step is 0.06 m/s, ~30% of the goal speed. The velocity success test was then failed about half of the time,
   whatever the policy did. (Not fully certain: the analytic estimate may itself be off, since the root velocity may be
   the centre-of-mass velocity. v3.1 logs a direct test.)
2. **Rushing.** v_par rose from 1.0 to 1.23 over training. Each pass pays a bonus, and the goal moves on as soon as the
   tool arrives, so going faster means more passes per second. With the velocity error dominated by jitter, the q_v
   cost of going 20% too fast was small (|dv| 0.53 → 0.57), so rushing paid.

Leo's trajectory experiment (pose-velocity repo, `--goal-mode trajectory`, MuJoCo, welded tool, PPO from scratch)
reached level 0.2 in 10M steps, against level 0 with random goal points. His setup also has a per-step velocity
tracking term and a 0.1/0.2/0.4 s preview, which supports two of the changes below. It does not speak to the jitter:
his head velocity is MuJoCo's analytic site velocity of a welded tool.

**v3.1 changes** (`trajectory.yaml`, defaults of the new keys reproduce v3)

| Change | Setting | Why |
|---|---|---|
| Head velocity averaged over a short window, for reward, success and observation | `velWindow: 3` (50 ms) | Position jitter of e mm becomes e/(k·dt) in velocity, so a 3-step window cuts it to a third. Impulse in force tasks depends on the tool's momentum, not on millimetre jitter. Cost: lag of ~25 ms, at most ~0.075 m/s at the 3 m/s² acceleration limit |
| Per-step velocity penalty on moving waypoints | `denseVelPenalty: 10`, `denseVelCap: 1.5`: each moving step pays −10 × min(\|v − v_g\| / max(\|v_g\|, 0.1), 1.5) | A pass bonus is ~100 every ~8.6 steps (~12 per step); 20% too fast is +20% passes, ~+2.4 per step; the penalty adds −2 per step for that, and q_v drops too. A penalty (not a positive per-step reward as in Leo's time-indexed setup) because our goals wait for the tool: a positive per-step reward would pay for dawdling. It never pays to abandon a block (~26 penalty per waypoint vs ~100 bonus) |
| Preview of later waypoints | `previewOffsets: [3, 7]` → new obs `goal_preview` (30 dims: keypoints + velocity of waypoints 3 and 7 ahead, clamped to the end stop), policy and critic | With only the next waypoint (~0.15 s ahead at level 0) the policy cannot see turns and stops coming. Now 1, 3 and 7 waypoints ahead (~0.15, 0.4, 1 s) |

Inputs grow from 164/189 to 194/219; starting from v3 they are zero-widened (outputs unchanged at the start).

**New diagnostics** (end of every `[trajectory]` line, and `traj/*` in TensorBoard)
- `windows 1/3/5: v_perp a/b/c |dv| d/e/f`: the same passes judged with 1-, 3- and 5-step velocity windows. If v_perp
  falls clearly from 1 to 5 steps (e.g. 0.5 → 0.15), the jitter diagnosis is confirmed; if it hardly changes, the
  sideways velocity is real and needs another fix.
- `cruise speed slope s corr r`: over passes at ≥ 90% of their block's peak speed, the regression of the head speed
  along the path on the commanded speed. Block peak speeds vary (0.5–1 × v_max), so this is the direct test of
  **whether the policy uses the velocity input**: following the command gives a slope near 1, while a policy that
  moves every block at its own pace gives a slope near 0. (Within a block, any policy speeds up and slows down,
  which is why only cruise passes are used.)
- `vel pen/step`: the mean velocity penalty per moving step.

**Pilot before the A100 run.** Since an A100 run costs a day of queueing, v3.1 is first run as a ~1 h pilot on a MIG
slice: `slurm/7_pilot_traj_mig.sbatch`, 768 envs, 2000 epochs, from the v3 checkpoint. Its first lines come from the
critic warmup (actor frozen), so they measure v3's own policy under the new diagnostics, which is the baseline.

Go / no-go for the A100 run, judged on the last third of the pilot (thresholds are judgement calls, not tuned):
- cruise speed slope clearly above the warmup baseline and ≥ ~0.6, with corr ≥ ~0.6 (it uses the velocity input);
- v_par within ~0.9–1.1 (no rushing);
- waypoint success above 0.5, and the curriculum moves up at least twice;
- static success ≥ ~0.85;
- vel pen/step falling.

If the slope stays at the baseline, the policy is not using the velocity input, and the A100 run should wait for a
redesign. If everything passes, the A100 run can start from the pilot's last checkpoint (same inputs).

```bash
sbatch --export=ALL,NAME=18_traj31_pilot,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```

**Pilot baseline (job 24318992, step 400 ≈ epoch 25, right after the critic warmup: essentially v3's own policy).**

| | value |
|---|---|
| windows 1/3/5: v_perp | 0.46 / 0.44 / 0.38 |
| windows 1/3/5: \|dv\|/\|v_g\| | 0.74 / 0.70 / 0.64 |
| cruise speed slope / corr | −0.01 / −0.00 (169 passes) |
| v_par | 1.14 |
| vel pen/step | −7.39 |
| waypoint success / static success | 0.53 / 0.97 (the curriculum moved up to 0.05) |

- **The jitter diagnosis is mostly wrong.** Position jitter would shrink v_perp several-fold from a 1- to a 5-step
  window; it only falls from 0.46 to 0.38. Most of the sideways velocity is real motion on a timescale longer than
  ~80 ms (the head weaving across the path, possibly from the tool's orientation wobbling, since the head velocity
  includes ω × r). The 0.48 fd_vs_analytic gap in v3 is then more likely an error of the analytic estimate (root
  velocity at the centre of mass) than jitter. The 3-step window still removes the high-frequency part and stays.
- **v3 does not use the velocity input at all**: the cruise speed slope is 0. It moves every block at its own pace,
  whatever the commanded speed. This is the baseline the pilot has to beat.
- The velocity penalty is larger than estimated (−7.4 per moving step, since |dv| is 0.7 rather than ~0.3), against
  ~12 per step from pass bonuses. Abandoning a block still does not pay (~64 penalty vs ~100 bonus per waypoint), but
  the margin is smaller; watch the abandon rate.
- The pilot was restarted (`19_traj31_pilot`) after a logging fix: the cruise regression from a single 16-step window
  was often undefined, and TensorBoard printed a warning for every NaN. It now pools passes until there are 300.

**Pilot 24319098 (`20_traj31_pilot`), first 1200 steps (~75 epochs), and the changes it led to.**

| step | level | arm | wp succ | v_par | v_perp (trans / rot) | omega at pass | toward-path | cruise slope (corr) |
|---|---|---|---|---|---|---|---|---|
| 400 | 0.00 | ×1.50 | 0.53 | 1.14 | 0.44 (0.32 / 0.30) | 1.83 rad/s | −0.09 | 0.28 (0.14) |
| 800 | 0.05 | ×1.73 | 0.54 | 1.21 | 0.44 (0.35 / 0.27) | 1.62 rad/s | −0.06 | 0.30 (0.17) |
| 1200 | 0.10 | ×1.95 | 0.40 | 1.38 | 0.60 (0.42 / 0.43) | 1.78 rad/s | −0.23 | 0.33 (0.16) |

(The single-window slope of −0.01 in the earlier pilot was noise; pooled over 350+ passes, the starting policy's
cruise slope is ~0.3 with a weak correlation of ~0.15.)

1. **The arm-speed multiplier was a moving target.** It scales the policy's actions, and it rose with the level
   (×1.5 → 1.73 → 1.95), so each level step made the same actions ~15% faster. v_par rose with it (1.14 → 1.21 →
   1.38), and v3's "rushing" (1.0 → 1.23 as its arm went ×1.5 → 1.73) was largely this too. Now constant at ×1.725,
   the value v3 trained at. Whether that is fast enough for the top speeds (0.6 m/s) has to be checked when the
   curriculum gets there: the head / goal speed ratio on fast cruise passes will show saturation.
2. **The curriculum moved up before anything was learned.** With epsV 0.6 at level 0 (and the smoother windowed
   velocity), the untrained policy already passed 53% of waypoints, so the level rose twice in ~50 epochs. epsV now
   starts at 0.45, so the level rises only once velocity tracking improves.
3. **Half of the sideways velocity is the tool turning.** The tool turns at ~1.8 rad/s while passing waypoints of
   level-0 blocks, which ask for no rotation at all; trans and rot contribute about equally to v_perp. toward-path is
   ~0 or negative, so this is not a correction back to the path. Added: the goal angular velocity of each waypoint
   (from consecutive waypoint orientations and speeds, `waypoint_angular_velocity`) and a per-step penalty
   `−denseOmegaPenalty · min(|ω − ω_g| · omegaLever / max(|v_g|, 0.1), 1.5)`, with denseOmegaPenalty 3 and omegaLever
   0.1 m (so 1 rad/s of error counts like 0.1 m/s of head velocity error).
4. The linear velocity penalty goes from 10 to 6, so that both penalties together stay well below the pass bonuses
   (at the pilot's starting errors: about −4.2 − 2.7 ≈ −7 per moving step against ~+12; ~60 vs ~100 per waypoint, so
   abandoning a block still never pays). Rushing by 20% still does not pay: −1.2 per step from the penalty plus ~−2.3
   from the lower q_v, against +2.4 from more passes.

**Pilot 24319139 (`21_traj31_pilot`), first 1200 steps.** Level stayed at 0 and the arm at ×1.73, as intended. But
nothing improved: v_perp 0.46 → 0.52, omega ~1.8 rad/s, cruise slope ~0.27 (corr ~0.13), and v_par 1.22–1.27 even
with the arm multiplier constant. The time-averaged head / goal speed is only 0.21 / 0.20 (1.05), while at passes v_par
is 1.25. Passes are sampled in proportion to speed (a fast head crosses waypoints more often), so a pass average of
1.25 against a time average of 1.05 means the speed varies a lot (coefficient of variation ~0.4).

Hypothesis: **stop-and-go**. The released policy brakes at every goal it gets close to (that is what holding a pose
needs), and the current waypoint, 3 cm ahead, is its goal. So it brakes at each waypoint and speeds up again when the
goal moves on. That gives a speed oscillation at the waypoint rate, and with it the wobble. Two additions test this:
- diagnostic `speed/goal by distance to wp far/mid/near` (> 2 cm, 1–2 cm, < 1 cm still to go) and the speed's CV
  over moving steps. Braking at each waypoint shows as far > mid > near and a large CV;
- option `goalLeadWaypoints`: while moving, the pose shown as the goal (the official goal observation and keypoint
  reward) is that many waypoints ahead. Passing, success and the velocity terms still use the current waypoint. The
  lead is fixed, not speed-dependent: a speed-dependent lead would put the commanded speed into the pose goal (like
  Leo's pose-chain baseline), and the project question is whether the explicit velocity input helps.
Two pilots run side by side: lead 0 (diagnostics only) and lead 2 (6 cm). The lead's effect on the released policy's
behaviour is visible from the first lines, before any learning.

**Deterministic play (no training, `--play`, `slurm/8_play_traj_mig.sbatch`) rules out exploration noise.**

| | v3 deterministic (job 24319251) | pilot ep 250 deterministic (24319254) | training logs (sampled actions) |
|---|---|---|---|
| speed CV | 0.80–0.93 | 0.75–0.85 | 0.83–0.92 |
| speed/goal far / mid / near | 0.55–0.59 / 0.98 / 0.99–1.03 | 0.58–0.64 / 0.97–1.00 / 1.08–1.09 | 0.58–0.62 / 0.93–0.98 / 0.98–1.04 |
| omega at pass | 1.44–1.53 rad/s | 1.47–1.72 rad/s | 1.67–1.90 rad/s |
| v_perp | 0.42–0.43 | 0.42–0.53 | 0.46–0.52 |
| cruise slope (corr) | 0.14–0.25 (0.06–0.10) | 0.00–0.15 (0.00–0.08) | ~0–0.3 (~0–0.15) |

- The policy's **mean** motion surges, too: slow (0.6 of the goal speed) just after the goal moves on, full speed just
  before the next waypoint. Exploration noise adds only a little rotation.
- 250 epochs of v3.1 training did not change the mean behaviour.
- Reading: the released policy was trained to reach a goal and stop there. It carries on past the waypoint, then
  brakes for the goal it has just reached (with a delay), finds the goal 3 cm further on, and speeds up again: one
  surge per waypoint (~7 Hz at 0.2 m/s), with the wobble that comes with it. A goal shown 2 waypoints ahead
  (lead 2) only made it faster and worse, because the goal still jumps.

**Option `goalSlide`.** While moving, the shown goal (official goal observation and keypoint reward) slides
continuously along the path, one spacing ahead of the head: the pose between waypoints idx and idx + 1 at
f = clamp(1 + along / ds, 0, 1) (`sliding_goal_fraction`). It is never reached, so the policy has no reason to brake,
and it never jumps: when the goal advances, the shown pose is the same (f = 1 on idx equals f = 0 on idx + 1).
Passing, success and the velocity terms still use the current waypoint; the lead (one spacing) does not depend on the
commanded speed. Its effect on the released behaviour is checked first in deterministic play (~20 min), before any
training.

## 21. The official SimToolReal training setup, and what it means for velocity goals

Sources: the paper's appendix (arXiv 2602.16863v2), `isaacgymenvs/cfg/task/SimToolReal.yaml`,
`cfg/train/SimToolRealPPO.yaml` and `env.py` (`pre_physics_step`, `post_physics_step`).

| | official setting |
|---|---|
| control | 60 Hz (sim 120 Hz) |
| arm action | delta on the previous joint target, k = dofSpeedScale × dt = 1.5/60 = 0.025 rad per unit action, then EMA with α_arm = 0.1: target_t = target_{t−1} + α·k·a. So the arm joint targets move at most **α·k·60 = 0.15 rad/s** (× our arm multiplier) |
| goals | first goal random in the workspace; then delta goals within 0.1 m and 90°; success = within ε for 10 (non-consecutive) steps; ε curriculum 7.5 cm → 1 cm |
| deployment | goals from a human video, **downsampled to 3 Hz**, advanced when within 2 cm; nothing is timed |
| reward | keypoint progress 200 × max(d* − d, 0), success bonus 1000, lifting, approach; arm penalty 0.03 × Σ\|q̇_arm\| |
| perturbations | random object forces (paper: 5 N; config 20 × mass) and torques (0.5 Nm; 2 × mass), each env drawing a probability in [0.001, 0.1] per step; forceDecay 0, so each is a one-step kick |
| delays / noise, resampled **every step** | action delay 0–3 steps; observation delay 0–3; object-pose delay 0–10 steps (up to 167 ms) plus 1 cm / 5° noise; joint-velocity noise 0.1 rad/s |
| policy / RL | LSTM 1024 + MLP [1024, 1024, 512, 512], asymmetric critic, SAPG (6 blocks of 4096), 24576 envs, lr 1e-4, entropy 0.005, clip 0.1 |

What this means for our velocity goals:
1. **The released policy was never asked for speed.** Each goal is reached and held; goals in deployment come at 3 Hz
   and wait for the tool. Moving through waypoints at a commanded speed is a new behaviour, not a refinement.
2. **The arm is rate-limited.** At ×1.725 the joint targets move at most ~0.26 rad/s; with ~0.5–1 m from the joints to
   the head that is roughly the speed range of our level-0 goals (0.18–0.35 m/s). If the policy is at that limit,
   it cannot follow faster commands (cruise slope ~0) and its control is near bang-bang. v1 raised the multiplier up
   to ×6 for exactly this reason; section 20 fixed it at ×1.725 to stop it changing with the level.
3. **Every-step randomization was on in all pilots and in the "deterministic" play runs**: random kicks to the tool,
   a random action delay resampled each step (so the executed action sequence is reshuffled), and an object pose that
   is delayed by a random 0–10 steps and noisy each step. Deterministic play only removed the policy's sampling noise,
   so section 20's conclusion that the surging is the policy's own behaviour was premature: these env-side effects
   could produce much of the speed variation, the sideways velocity and the ~1.5 rad/s turning.
4. Our `goal_velocity` observation uses the true head velocity, while the policy sees the tool pose delayed and noisy.
   That is fine in simulation, but not deployable as is.

Next tests, all deterministic play of the v3 checkpoint (~20 min each, no training), compared with job 24319251
(randomization on, ×1.725):
- `NODR=1`: per-step randomization off. If CV, omega and v_perp drop sharply, the measurements (and the penalties)
  were dominated by the randomization, not by the policy.
- `NODR=1 ARM=3.45`: also twice the arm speed limit. New diagnostics: arm action saturation (share of |a| > 0.95)
  and head speed on slow (goal < 0.22 m/s) vs fast (> 0.28 m/s) cruise passes. If the fast passes reach a higher head
  speed only with the higher limit, the arm limit caps the speed.

## 22. What the deterministic play runs showed, and v3.2

Deterministic play of the v3 checkpoint at level 0 (the two runs ran out of MIG memory after ~7 min, but printed the
first lines; the play script now uses 384 envs):

| | randomization on, ×1.725 (24319251) | randomization off, ×1.725 (24319336) | randomization off, ×3.45 (24319337) |
|---|---|---|---|
| v_perp | 0.42–0.43 | 0.22 | 0.27–0.29 |
| omega at pass | 1.44–1.53 rad/s | 0.84–0.98 | 0.99–1.01 |
| \|dv\|/\|v_g\| | 0.71–0.74 | 0.50–0.52 | 0.61–0.67 |
| waypoint success (epsV 0.45) | 0.38 | 0.56–0.57 | 0.43–0.50 |
| speed CV | 0.80–0.93 | 0.63–0.74 | 0.59–0.63 |
| speed/goal far / mid / near | 0.57 / 0.98 / 1.0 | 0.71–0.78 / 0.98–0.99 / 0.85–0.89 | 0.87–0.89 / 1.26–1.28 / 1.29–1.33 |
| arm actions \|a\| / share > 0.95 | – | 0.88 / 0.78 | 0.90 / 0.81–0.82 |
| cruise goal → head, slow / fast | – | 0.20 → 0.20–0.22 / 0.31 → 0.25 | 0.20 → 0.27–0.28 / 0.30–0.31 → 0.30–0.33 |
| cruise slope (corr) | 0.14–0.25 (0.06–0.10) | 0.19–0.20 (0.11) | 0.39–0.59 (0.23–0.35) |

1. **The per-step randomization caused about half of the sideways velocity and of the turning** (v_perp 0.42 → 0.22,
   omega 1.5 → 0.9 rad/s), and a third of the velocity error. The penalties of v3.1 were largely paying for
   random kicks and reshuffled delayed actions, which the policy cannot change; that is consistent with no learning.
2. **The arm limit caps the speed.** At ×1.725, fast cruise goals (0.31 m/s) only reach 0.25; at ×3.45 they are
   reached. The cruise slope doubles (0.2 → 0.4–0.6) just from the higher limit, before any training.
3. **The released policy drives the arm saturated** about 80% of the time while moving (|a| > 0.95), at either limit:
   it moves as fast as the arm allows, so its speed is set by the limit, not by the command. With the higher limit
   slow goals are overshot (0.20 → 0.27). Following a commanded speed means leaving saturation, which is exactly the
   skill fine-tuning has to teach; the velocity penalties reward it.
4. Without randomization the per-waypoint pattern is weaker but still there (slower just after the goal moves on), and
   the speed CV is still ~0.6. The sliding goal (section 20) targets this part.

**v3.2** (from the v3 checkpoint):
- per-step randomization off during fine-tuning (`--no-step-randomization`, `NODR=1`), matching the conditions of the
  official evaluation. Cost: the fine-tuned policy loses that part of its sim-to-real robustness training; it can be
  reintroduced once velocity tracking works;
- arm multiplier constant ×3.45 (`armSpeedMult: [3.45, 3.45]`; level-0 speeds need the headroom; whether it suffices
  for the top speeds is checked when the curriculum gets there);
- epsV starts at 0.35, so the curriculum only moves up once velocity tracking improves over the ~50% the untrained
  policy reaches;
- two pilots side by side: without and with the sliding goal (`goalSlide`).

Go / no-go for the A100 run, as in section 20, now judged on the cruise slope (start ~0.4–0.6), the saturation share
(start ~0.8; following the command needs it lower), the speed CV, and |dv|.

## 23. v4: time-indexed reference (`--task timed`, `SimToolRealTrajectoryTimed`)

**Why.** In the v3.2 pilots (`31_traj32_pilot`, `32_traj32_pilot_slide`; randomization off, ×3.45), 1300 epochs made
the policy *faster*, not more accurate: v_par 1.43 → 1.63, slow cruise 0.20 → 0.32 m/s, |dv| 0.68 → 0.88, waypoint
success 0.28 → 0.18. With event-driven waypoints, reaching each waypoint sooner brings every later reward sooner
(the pass bonuses, the end stop's hold bonus and success, the next blocks), discounting favours early rewards, and
fewer moving steps also means fewer penalty steps. The velocity penalties could not outweigh that. This is the
official task's logic (reach each goal as fast as possible), which the released policy brings with it.

**What changes** (only the moving part of a motion block; blocks, chaining, sampler, holds, curriculum class,
windowed head velocity, arm multiplier ×3.45 and per-step randomization off all stay):

| | event-driven (v3–v3.2) | time-indexed (v4) |
|---|---|---|
| when the goal moves on | when the tool reaches / crosses the waypoint | on a clock: the reference follows the sampler's own schedule, whatever the tool does |
| the goal shown to the policy | the current waypoint pose | the reference pose now |
| goal_lookahead / goal_preview | the waypoints 1 / 3 / 7 ahead | the reference 0.1 / 0.25 / 0.5 s ahead (`previewSteps: [6, 15, 30]`) |
| reward while moving | bonus at each pass (+ v3.1 penalties) | every step: wPos exp(−d/σ_pos) + wVel exp(−\|v − v_ref\|/(σ_v max(\|v_ref\|, 0.1))), 5 + 5 at most |
| official keypoint-progress term | on | off while moving (the reference moves) |
| end of the moving part | the last waypoint passed | the scheduled end; then the end stop (official hold) |
| tool falls behind | the goal waits | more than 15 cm (keypoint distance) off the reference = lost: the goal goes to the end stop, which cannot be completed before the scheduled end |
| rushing | brings the next rewards sooner | gains nothing: the block lasts the same time; it only lowers the tracking reward |
| dawdling | costs only velocity reward | lowers the tracking reward; 15 cm behind = lost |

Details and why:
- **Schedule** (`waypoint_times`): waypoint k is due at Σ Δs / mean(v_{k−1}, v_k), from rest at the block start. This
  is exact for constant acceleration, and it is the timing the sampler's speed profile implies.
- **Reference between waypoints** (`interpolate_reference`): the head follows a cubic Hermite curve through the
  waypoints, with the waypoint velocities as tangents, so the reference head position and the reference velocity come
  from the same curve (CPU test: |d(head)/dt − v_ref| / |v_ref| = 0.1% at level 0, 0.3% at level 1; linear
  interpolation was 22% off). The orientation is slerped at the fraction of distance covered; the tool origin is
  rebuilt from the reference head and orientation.
- **Velocity term**: the windowed head velocity (3 steps) is compared with the reference velocity at the centre of
  that window, so the window's 25 ms lag is not counted as error.
- **Lost never pays**: the remaining scheduled steps of a lost block count as failed tracking steps for the
  curriculum and earn nothing, and its end stop only starts counting at the scheduled end.
- **Per-goal timer** (the official 600-step limit per goal): restarted whenever the reference passes a waypoint, as
  reaching a goal would. Blocks last 1.5 s on average at level 0 (5.2 s at most) and 3.4 s at level 1 (up to ~14 s).
- **Curriculum**: decided on the tracking success of scheduled moving steps (keypoint distance ≤ epsKp and
  |v − v_ref| < epsV × max(|v_ref|, 0.1)), every 100k such steps; up at ≥ 0.5 with the static guard. Tracking ranges
  (`timed:` in `trajectory.yaml`): σ_pos 5 → 1 cm, σ_v 0.5 → 0.15 (Leo: 0.5), epsKp 6 → 1 cm, epsV 0.4 → 0.15.
- **Level-0 speed limit 0.3 m/s** (was 0.35): at ×3.45 the arm tops out at about 0.33 m/s (section 22), and a
  time-indexed reference faster than the arm cannot be followed.
- Inputs are the same as v3.1 (194 / 219), so the v3 checkpoint is widened exactly as before; goal_lookahead and
  goal_preview change meaning (time-ahead instead of waypoints-ahead).

**Relation to the project question.** This is how our model is trained; the comparison stays the released
SimToolReal policy (pose goals, reached one after another, as in its paper) against ours on the same contact tasks.
A pose-only policy trained with the same timed goals is an optional ablation (section 19's deferred control run).

**Known open issue: the speed range at higher levels.** The curriculum raises v_max to 0.6 m/s, but at ×3.45 the
released policy (which drives the arm saturated) reaches only ~0.33 m/s. Reaching 0.6 m/s needs roughly ×7. Whether to
raise the multiplier (larger shift from the released policy's training) or cap the speed range is to be decided once
the pilot shows the policy can track at level 0.

**New log line** (`[trajectory] step ... (timed)`): track succ, lost rate, keypoint distance d to the reference, q_pos,
q_v, |dv|/|v_ref|, v_par / v_perp (relative to the reference speed and direction), lag (along the reference direction,
+ = ahead) and lateral offset, head / reference speed, speed CV, arm action saturation, angular speed, v_perp
translation / rotation, cruise slope and slow / fast cruise speeds, static success, blocks (started / done / failed /
chained / infeasible), moving-step share, tracking reward per moving step.

**Pilot** (MIG, from the v3 checkpoint, randomization off):
```bash
sbatch --export=ALL,NAME=33_timed_pilot,CKPT=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth,NODR=1 \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```
What to look for: the first lines (critic warmup) give the starting point. Learning shows as track succ and q_v going
up, |dv| and v_par → 1, lag shrinking, slow cruise speed approaching 0.2, saturation dropping, the cruise slope rising,
and the lost rate staying low. If track succ already starts ≥ 0.5, the curriculum would rise without learning: then
tighten epsV.

## 24. Smoke test stage 1 (deterministic play of v3 in the timed task) and the changes it led to

All runs: v3 checkpoint, no training, deterministic actions, per-step randomization off, 384 envs. Play mode leaks GPU
memory and stops after ~13 min with an out-of-memory error, after ~22 log lines; that does not affect the readings.

| | level 0, ×3.45 (24319653) | level 0.5, ×3.45 (24319755) | level 0.5, ×6 (24319756) | level 0, ×6 (24319757) |
|---|---|---|---|---|
| track success | 0.67–0.76 | 0.35–0.40 | 0.16–0.18 | 0.38–0.41 |
| lost rate | 0–0.06 | 0–0.13 | 0.11–0.25 | 0–0.03 |
| d to the reference | 1.1–1.2 cm | 1.9–2.2 cm | 1.9–2.1 cm | 1.1–1.3 cm |
| \|dv\|/\|v_ref\| | 0.32–0.40 | 0.40–0.50 | 0.59–0.65 | 0.55–0.61 |
| v_perp | 0.24–0.30 | 0.30–0.39 | 0.44–0.50 | 0.43–0.46 |
| lag / lateral | ~0 / 0.6 cm | −0.3 to −0.4 / 0.8 cm | −0.1 to −0.2 / 0.9 cm | ~0 / 0.6–0.7 cm |
| speed CV | 0.70–0.85 | 0.94–1.04 | 1.10–1.30 | 0.85–1.13 |
| omega | 0.70–0.78 rad/s | 0.95–1.10 | 1.14–1.37 | 0.89–1.01 |
| cruise slope (corr) | 0.85–1.05 (0.58–0.73) | 0.66–0.81 (0.45–0.61) | 0.82–1.03 (0.38–0.55) | 0.94–1.05 (0.42–0.50) |
| cruise ref → head, fast | 0.28 → 0.17–0.27 | 0.34–0.36 → 0.28–0.30 | 0.34–0.36 → 0.31–0.34 | 0.28–0.29 → 0.27–0.33 |
| static success | 0.95–0.97 | 0.91–0.97 | 0.87–0.93 | 0.91–0.97 |
| moving-step share | 0.44–0.50 | 0.53–0.57 | 0.53–0.55 | 0.46–0.49 |

1. **The timed design works**: blocks start and finish, the tool stays ~1–2 cm from the reference with almost no
   lag, almost nothing is lost, static goals are unaffected.
2. **A pose goal that moves already gives the right speed on slow, smooth paths**: the untrained policy simply
   pursues the moving goal (cruise slope ~1, compared with ~0.1–0.3 under event-driven waypoints). This matches what
   the project starts from: SimToolReal does well on slow tasks; what it lacks is abrupt acceleration and
   deceleration and velocity changes at contact (e.g. hammering). Those are what the velocity input has to add, and
   what training and evaluation must contain.
3. **×6 is worse than ×3.45** at both levels (track success 0.18 vs 0.38 at level 0.5, 0.40 vs 0.72 at level 0;
   larger |dv|, v_perp, turning and loss), for only slightly faster top speeds. The policy drives the arm saturated,
   and a larger gain makes that bang-bang control sloppier. **Decision: the arm stays at ×3.45**, and the speed range
   stops at what that arm reaches: `vMax: [0.3, 0.4]` (was up to 0.6).
4. Track success 0.67–0.76 at level 0 means level 0 is already easy for the timed task; the curriculum moving up is
   warranted this time (tracking is genuinely good, unlike section 20).

**Abrupt acceleration and deceleration in training.** With `aMax` fixed at 3 m/s² and smooth ramps over 15–60% of the
path, the training references hardly contained any (median of each block's largest deceleration: 0.6 m/s² at level 0,
0.9 at level 1; per-step p90 ~1 m/s²). Changes (all in `trajectory.yaml`, ranges from level 0 to level 1):
- `aMax: [3.0, 6.0]` m/s² along the path;
- `abruptFrac: [0.0, 0.5]`: that share of speed-up and of slow-down ramps (drawn separately) is made as short as aMax
  allows (strike-like starts and stops), `TrajParams.abrupt_frac`;
- `rampUpMin` / `rampDownMin: [0.15, 0.05]`: the shortest ordinary ramp, as a fraction of the path;
- `spacing: 0.0075` m, `kMax: 192` (was 0.03 / 48): the waypoints cap the realised acceleration at about
  v² / (2 spacing). With 3 cm, even the shortest ramps reached only ~2.4 m/s²; with 0.75 cm, 4.1 m/s² (median of each
  block's largest deceleration, all ramps abrupt). At level 1 the per-step reference acceleration now has p99 3.7 m/s²;
  the reference stays consistent (|d(head)/dt − v_ref| / |v_ref| 0.9%).

**New diagnostics** (end of the log line): `a_max`, and tracking by phase of the reference's speed profile:
accelerating (a_ref > 1 m/s² along the path), steady, decelerating (a_ref < −1): the share of moving steps in each,
|v − v_ref| in m/s, and the lag in cm. This measures directly what the project is about: whether the policy keeps up
with abrupt speed changes.

Not addressed in training: contact. When hammering, the nail stops the tool; the policy does not brake. Evaluation
references for strikes must therefore keep their speed through the contact point (follow-through), not stop there.

**Next: smoke test stage 2** (MIG):
```bash
CK=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth
# training runs with the new reward (300 epochs, level 0 upward)
sbatch --export=ALL,NAME=39_timed_smoke,CKPT=$CK,NODR=1,EPOCHS=300 finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# baseline at level 1 with abrupt ramps: is it feasible (lost rate), and how far behind is the policy in the
# accelerating / decelerating phases before any training
sbatch --export=ALL,NAME=40_play_timed_L1,CKPT=$CK,NODR=1,LEVEL=1.0 finetune_velocity/slurm/8_play_traj_mig.sbatch
```

## 25. Smoke test stages 2–3: action saturation, the bounds-loss fix, two tool fixes, and the main v4 run

All runs: start from the v3 checkpoint (`runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth`), timed task,
per-step randomization off (`NODR=1`), arm ×3.45. Play runs are deterministic, at fixed level 1, 384 envs; numbers
are means over all `[trajectory]` lines of a run (each line covers only ~20 blocks, so single lines are noisy).

**Stage 2** (job 24320534, 300 epochs from level 0): no rushing (v_par 0.48 → 0.46, flat), but a slow drift: turning
(omega) 1.03 → 1.24 rad/s, tracking reward per step 5.95 → 5.66, static success 0.96 → 0.91.

**Stage 3 pilot `41_timed_pilot_L05`** (job 24320709, `initLevel=0.5`, official `bounds_loss_coef` 1e-4): the
curriculum fell 0.5 → 0.25 and training track success stayed at 0.21. TensorBoard: `bounds_loss` ~60 throughout
(the arm action means sit around ±4, far outside the ±1 clip), arm saturation while moving 0.70, entropy constant
at 48.9 (exploration σ ≈ 1.3 per dimension, wider than the whole action range).

**Bounds-loss fix, pilot `43_timed_pilot_bounds`** (job 24320768, same as 41 plus
`train.params.config.bounds_loss_coef=0.01`): `bounds_loss` 92 → 2, training saturation 0.70 → 0.57. Training
statistics got worse (track success 0.16, curriculum 0.5 → 0), which is expected: with the means back near ±1, the
σ ≈ 1.3 sampling noise flips the sign of many actions, so the sampled rollouts are noisier. Deterministic play
separates this from the policy itself:

| level 1, deterministic | untrained (24320651) | 41 ep 250 (24320771) | 43 ep 250 (24321037) | 43 ep 1000 (24321275) |
|---|---|---|---|---|
| lost rate | 0.37 | 0.42 | 0.30 | 0.40 |
| track success | 0.05–0.06 | 0.03 | 0.065 | 0.063 |
| tracking reward / moving step | 1.92–2.09 | 1.71 | 2.13 | 2.02 |
| \|dv\| decelerating, m/s | 0.125–0.163 | 0.165 | 0.143 | 0.148 |
| static success | — | 0.90 | 0.88 | 0.84 |
| arm saturation (deterministic) | — | 0.71 | 0.28 | 0.26 |
| failed / started blocks | — | 55 / 422 | 60 / 393 | 80 / 333 |

Conclusions:
1. The default bounds loss lets the arm means drift far past the clip; training then makes the policy worse within
   250 epochs (41). With `bounds_loss_coef=0.01` it no longer degrades (43 stays at the untrained level after 1000
   epochs), and the deterministic arm actions are no longer bang-bang (saturation 0.71 → 0.28), which speed control
   needs.
2. 43 does not improve from epoch 250 to 1000 either. A 1-h pilot (2000 epochs, ~25 M frames) cannot show learning:
   v1 needed ~60 M frames for +0.1 success. Pilots of this size detect degradation, not learning.
3. `info/kl` jumps between normal values (0.008–0.05) and 1–5. Cause (rl_games `augment_batch_for_mixed_expl`): SAPG
   trains each block on other blocks' data relabelled with its own embedding, but the stored old μ / σ of those
   samples are the collecting block's, so the reported KL includes the difference between blocks. The adaptive
   learning rate stayed between 1.5e-5 and 2.5e-4 (mostly 3e-5–7.5e-5; base 5e-5), so it did not stall training.
   The official training uses the same setup.

**Tool fixes.**
- Play runs ran out of memory after ~8000 steps: rl_games' player appended every step's observations (on the GPU) to
  `obs_buffer`, needed only for `save_obs`. Now kept only with `save_obs` (`rl_games/rl_games/common/player.py`);
  memory stays at ~2.5 GB and a play run uses its full 25 min (46 lines instead of 22).
- A job stopped by its time limit lost Python's buffered output (play job 24321142 had no statistics after 25 min):
  `_common.sh` now sets `PYTHONUNBUFFERED=1`.

**Main v4 run, with an early-warning pilot.** Both use the 43 settings (v3 checkpoint, `NODR=1`,
`bounds_loss_coef=0.01`, curriculum from level 0):
```bash
CK=runs/40_traj_v1/nn/last_40_traj_v1_ep_3500_rew__20736.18_.pth
# 8-h MIG pilot (job 24322601): up to 16000 epochs (~200 M frames), a checkpoint every 250 epochs
sbatch --time=08:00:00 --export=ALL,NAME=47_timed_long_bounds,CKPT=$CK,NODR=1,EPOCHS=16000,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
# A100 main run (job 24322602): 24576 envs, 3500 epochs
sbatch --export=ALL,NAME=48_timed_a100_bounds,CKPT=$CK,NODR=1,EXTRA=train.params.config.bounds_loss_coef=0.01 \
    finetune_velocity/slurm/6_train_traj_a100.sbatch
```
The A100 queue is ~24 h, so the long pilot finishes first. Its checkpoints are played deterministically at level 1
and compared with the table above. If tracking improves (lost rate, track success, tracking reward, decelerating
|dv|), the A100 run goes ahead; if it degrades or stays flat, the A100 job is cancelled before it starts.
Not changed yet: the arm's exploration σ (≈ 1.3). Lowering it is the next candidate if the long pilot stays flat; it
has not been tested, so it is not in the main run.

## 26. Results of the main v4 run (`48_timed_a100_bounds`) and the 8-h pilot (`47_timed_long_bounds`)

Both ended as planned: the A100 run (job 24322602) completed 3500 epochs in 4 h 58 min; the MIG pilot (job 24322601)
stopped at its 8-h limit after 14786 epochs (a checkpoint every 250 epochs).

**Training statistics** (sampled actions; 9 points from start to end):

| A100 run 48 | start | end |
|---|---|---|
| curriculum level | 0 | 0 (never moved) |
| track success | 0.163 | 0.233 (rising throughout) |
| tracking reward / moving step | 4.82 | 5.15 |
| \|dv\| decelerating | 0.141 m/s | 0.111 m/s |
| arm saturation while moving | 0.555 | 0.529 |
| lost rate | 0.055 | 0.049 |
| bounds_loss | 90 | 1.0 |

The 8-h pilot moved the same way, with more noise (tracking reward 4.62 → 5.05, decelerating |dv| 0.127 → 0.116,
curriculum also at 0). With `bounds_loss_coef=0.01` the policy now improves steadily instead of only not degrading.

**Deterministic play of the final checkpoint** (`last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth`, 384 envs,
randomization off, 25 min each):

| | level 0: untrained (sec. 24) | level 0: run 48 (24326287) | level 1: untrained (24320651) | level 1: run 48 (24326286) |
|---|---|---|---|---|
| track success | 0.67–0.76 | **0.80** | 0.05–0.06 | **0.116** |
| lost rate | 0–0.06 | 0.015 | 0.37 | 0.39 |
| d to the reference | 1.1–1.2 cm | 1.43 cm | 2.7–2.9 cm | 3.04 cm |
| tracking reward / moving step | — | 6.94 | 1.92–2.09 | 2.31 |
| \|dv\| accel / steady / decel, m/s | — | 0.051 / 0.034 / 0.050 | — / 0.066–0.086 / 0.125–0.163 | 0.079 / 0.071 / 0.140 |
| arm saturation | ~0.8 (sec. 22) | **0.075** | — | 0.21 |
| omega, rad/s | 0.70–0.78 | 0.63 | — | 1.33 |
| static success | 0.95–0.97 | 0.97 | — | 0.92 |
| cruise slope | 0.85–1.05 | 0.86 | — | 0.69 |
| failed / started blocks | — | 40 / 1368 | — | 95 / 818 |

(The level-0 baseline in section 24 was measured before the abrupt-ramp changes; level 0 itself has `aMax` 3 and no
abrupt ramps in both, so it is close but not identical.)

Conclusions:
1. **The policy learned smooth speed control at the level it trained on.** At level 0 it tracks 80% of moving steps,
   the velocity error is 0.03–0.05 m/s in every phase, and the arm is no longer driven bang-bang (saturation ~0.8 →
   0.075). Static goals are unaffected (0.97).
2. **It did not learn abrupt acceleration and deceleration.** The curriculum never left level 0, so abrupt ramps
   (`aMax` 6, `abruptFrac` 0.5, short ramps) never appeared in training. At level 1 track success doubled
   (0.06 → 0.12) and the tracking reward rose, but the lost rate (0.39) and the decelerating error (0.14 m/s, twice the
   steady error) are unchanged. That is the capability the project is about.
3. **Why the curriculum stuck:** it moves up on the training track success (≥ 0.5), which is measured with sampled
   actions. With σ ≈ 1.3 the sampled rollouts reach only ~0.2 at level 0, while the same policy reaches 0.80
   deterministically. The threshold can never be met (and 0.2 is also the move-down threshold).

## 27. v4.1: scheduled curriculum with per-block difficulty (`curriculum.mode: schedule`, `mixLevels`)

**Why** (section 26): the level moved on the training tracking success, measured with sampled actions. With
σ ≈ 1.3 that stays at ~0.2 while the policy reaches 0.80 deterministically, so the level never left 0 and abrupt
acceleration / deceleration never appeared in training. Training longer would not fix it: the entropy (48.9) did
not change in 3500 A100 epochs or in the 14786-epoch pilot, so the noise does not shrink; at the observed rate
(+0.07 per 3500 epochs) reaching 0.5 would take ~13000 more epochs, and level 1 needs 20 such steps with tolerances
tightening at each.

**What changes** (timed task only; `finetune_velocity/trajectory.yaml`, `curriculum`):

| | v4 (`mode: success`) | v4.1 (`mode: schedule`, `mixLevels: true`) |
|---|---|---|
| what moves | one level for all blocks, ±0.05 on the training tracking success (≥ 0.5 up, < 0.2 down) | an upper limit L_max, rising linearly from `initLevel` to 1 over `rampSteps` control steps (16 per epoch) |
| brake | — | every `checkEvery` (160) steps: if the lost rate of that period is above `lostBrake` (0.25; ~0.05 in the v4 run) or static success below `staticGuard` (0.5), L_max does not advance for that period |
| level of a block | the global level | drawn per block, uniform in [0, L_max], rounded to `levelGrid` (0.1) |
| what the block level sets | — | the block's shape (speeds, `aMax`, abrupt ramps, bends, arcs, segments) **and** its tracking tolerances (`sigmaPos`, `sigmaV`, `epsKp`, `epsV`), so a block at level u is the same task as in a fixed-level evaluation at u |
| evaluation (`fixedLevel`) | fixed level | unchanged: mixing and schedule are off, every block at the fixed level |

Why mix instead of moving everything up: training keeps easy blocks (no forgetting of the level-0 skill) while the
hard ones appear; with L_max = 1, about 45% of blocks are at level ≥ 0.6 (u ≥ 0.55 rounds to ≥ 0.6). Why a lost-rate brake: lost blocks are a
sampled-action statistic that stays low when tracking works (~0.05 in the v4 run), so unlike tracking success it is
not dominated by the exploration noise; it stops the schedule if the hard blocks become infeasible for the policy.
The exploration σ is unchanged (one change at a time).

**Code.** `velocity_goals.ScheduledCurriculum` (schedule and brake), `trajectory_goals.draw_block_levels`,
`SimToolRealTrajectory._traj_params_at(level)`; in `SimToolRealTrajectoryTimed`: `traj_block_level` per env, blocks
of one level sampled together (`_sample_blocks`), tolerances per env (`_range_at`). Tests: `test_draw_block_levels`,
`test_scheduled_curriculum`.

**New log items** (TensorBoard and the end of the `[trajectory]` line): `traj/level` is now L_max;
`traj/block_level_mean`, `traj/hard_block_frac`, and for hard blocks (level ≥ `hardLevel`, 0.6):
`traj/hard_track_success` (over their moving steps), `traj/hard_lost_rate`, `traj/hard_dec_dv` (|v − v_ref| while
decelerating); `traj/sched_braked` (periods held). Lines `[trajectory] schedule: L_max ...` mark every 0.05.

**Smoke test (MIG, 1 h)** from the v4 main run's final checkpoint, with the ramp shortened so that L_max reaches 1
halfway (`rampSteps=16000`, ~1000 epochs):
```bash
python finetune_velocity/tests/test_trajectories.py   # first: CPU tests
sbatch --export=ALL,NAME=50_sched_smoke,CKPT=runs/48_timed_a100_bounds/nn/last_48_timed_a100_bounds_ep_3500_rew__22123.84_.pth,NODR=1,EPOCHS=2000,EXTRA="train.params.config.bounds_loss_coef=0.01 task.env.trajectory.curriculum.rampSteps=16000" \
    finetune_velocity/slurm/7_pilot_traj_mig.sbatch
```
What to check: the schedule line at start-up and the L_max lines; few or no holds; lost rate and static success
(overall and for hard blocks) do not collapse as L_max rises; fps close to the v4 pilots (~9k; blocks of up to 11
levels are sampled separately). Then deterministic play of its last checkpoint at levels 0 and 1, against section
26 (level 0: track success 0.80; level 1: 0.116, decelerating |dv| 0.140 m/s). A 1-h run is too short to show
learning on the hard blocks; it checks that the mechanism works and nothing breaks. If it passes, the A100 run uses
the default `rampSteps: 22400` (40% of 3500 epochs) from the same checkpoint.

### 27.1 Smoke test result (`50_sched_smoke`, job 24326526)

Mechanism: L_max rose as scheduled and reached 1 at ~epoch 1000; the mean block level then stayed at 0.50 (uniform
in [0, 1]). The brake never held the ramp; at L_max = 1 the lost rate (0.235–0.238) was close to `lostBrake`, and
18 periods were above it after the ramp had finished (counted, no effect). Speed: 5548 fps vs 7192 for pilot 43
(−23%, the per-level sampler calls; on the A100 the larger batches should amortize this; at −23% a 3500-epoch run
takes ~6.2 h, within the 8-h limit).

Training statistics, 8 equal segments of the 2000 epochs:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| L_max | 0.12 | 0.37 | 0.62 | 0.87 | 1 | 1 | 1 | 1 |
| lost rate | 0.045 | 0.081 | 0.135 | 0.191 | 0.235 | 0.237 | 0.238 | 0.237 |
| hard lost rate | 0.307 | 0.334 | 0.362 | 0.395 | 0.409 | 0.384 | 0.372 | 0.393 |
| hard track success | 0.049 | 0.042 | 0.031 | 0.031 | 0.032 | 0.030 | 0.032 | 0.033 |
| hard decelerating \|dv\|, m/s | 0.154 | 0.157 | 0.158 | 0.161 | 0.162 | 0.164 | 0.165 | 0.161 |
| static success | 0.919 | 0.901 | 0.886 | 0.879 | 0.871 | 0.866 | 0.858 | 0.863 |

The overall numbers fall because the task gets harder (segments 1–4); in segments 5–8 the task is fixed and they are
flat. Hard blocks show no learning yet (~1000 epochs at full mix, ~12 M frames — too short, as expected).

Deterministic play of the last checkpoint (`last_50_sched_smoke_ep_2000_rew__12563.4_.pth`) against run 48:

| | level 0: run 48 | level 0: smoke (24326894) | level 1: run 48 | level 1: smoke (24326893) |
|---|---|---|---|---|
| track success | 0.801 | 0.776 | 0.116 | 0.101 |
| lost rate | 0.015 | 0.035 | 0.392 | 0.434 |
| d | 1.43 cm | 1.40 cm | 3.04 cm | 2.97 cm |
| tracking reward / moving step | 6.94 | 6.90 | 2.31 | 2.26 |
| \|dv\| accel / steady / decel, m/s | 0.051 / 0.034 / 0.050 | 0.046 / 0.038 / 0.057 | 0.079 / 0.071 / 0.140 | 0.085 / 0.075 / 0.138 |
| static success | 0.972 | 0.933 | 0.923 | 0.870 |
| failed / started blocks | 40 / 1368 (2.9%) | 70 / 1013 (6.9%) | 95 / 818 (11.6%) | 104 / 522 (20%) |

Tracking quality at level 0 is kept (track success −0.025, same velocity errors). Robustness is a little worse at
both levels: static success −0.04 to −0.05 and about twice as many failed blocks (a block fails when its episode ends
before it finishes: the object fell or the goal timed out). Whether this is the transition to a harder task mix or a
lasting loss can only be told by a longer run; the A100 run's checkpoints are checked for it.

## 28. Results of the v4.1 A100 run (`52_v41_a100`, job 24327001)

Started from run 48's final checkpoint with the 27 settings (`rampSteps` 22400). It stopped at the 8-h limit after
2785 of 3500 epochs: **half the speed of run 48** (348 vs 700 epochs/h; the per-level sampler calls and longer,
harder blocks cost far more on the A100 than the −23% measured on MIG). L_max reached 1 at epoch ~1400, so
~1400 epochs ran at the full mix. The brake never held (lost rate 0.233–0.240 < 0.25).

Training statistics, segments 5–8 (L_max = 1, the task no longer changes): static success 0.911 / 0.909 / 0.912 /
0.911 (stable, unlike the smoke test); hard track success 0.045 → 0.053 (rising); hard lost rate 0.379–0.385
(flat); hard decelerating |dv| 0.163 → 0.160 m/s (almost flat).

Deterministic play of `last_52_v41_a100_ep_2250_rew_15055.737.pth` (the latest saved checkpoint):

| | level 0: run 48 | level 0: smoke | level 0: v4.1 ep 2250 (24330831) | level 1: run 48 | level 1: smoke | level 1: v4.1 ep 2250 (24330830) |
|---|---|---|---|---|---|---|
| track success | 0.801 | 0.776 | 0.805 | 0.116 | 0.101 | 0.120 |
| lost rate | 0.015 | 0.035 | 0.017 | 0.392 | 0.434 | **0.369** |
| d | 1.43 cm | 1.40 cm | **1.28 cm** | 3.04 cm | 2.97 cm | **2.71 cm** |
| tracking reward / moving step | 6.94 | 6.90 | 7.06 | 2.31 | 2.26 | **2.46** |
| \|dv\| accel / steady / decel, m/s | 0.051 / 0.034 / 0.050 | 0.046 / 0.038 / 0.057 | 0.044 / 0.034 / 0.052 | 0.079 / 0.071 / 0.140 | 0.085 / 0.075 / 0.138 | 0.072 / 0.072 / **0.139** |
| static success | 0.972 | 0.933 | 0.962 | 0.923 | 0.870 | 0.934 |
| failed blocks | 2.9% | 6.9% | 3.9% | 11.6% | 20% | 10.1% |

Conclusions:
1. The smoke test's loss of robustness was a transition: with longer training static success and failures are back
   near run 48 at both levels, and level-0 tracking is as good or slightly better (d 1.43 → 1.28 cm).
2. Level 1 improved modestly: lost rate 0.39 → 0.37, d 3.04 → 2.71 cm, tracking reward +6%.
3. **The decelerating error did not move** (0.140 → 0.139 m/s, still twice the steady error). The capability the
   project is about is still not learned.
4. A likely reason: decelerating steps are only ~3% of moving steps (`accel/steady/decel share` 0.03 / 0.94 / 0.03
   in every play log), so their tracking errors carry ~3% of the tracking reward. Mixing in hard blocks put abrupt
   ramps into training, but each block still spends most of its time cruising.

## 29. Force-task evaluation in Isaac Gym (design; implementation and runs in 29.1–29.3)

**Why.** The project asks whether velocity information makes the policy better at tasks that apply force. So far the
versions were judged on tracking statistics (e.g. the decelerating error); this evaluation measures force tasks
directly, for the released SimToolReal model, v4 and v4.1, before any further training changes.

**Source of the tasks.** Leo's `pose-velocity` repo (`tasks.py`, `TaskCfg`): plate, nail, sweep, slice,
slice_tomato, flick, in MuJoCo with a UR5e + LEAP hand and the tool welded to the palm; target forces are calibrated
per episode by rolling out an IK reference follower from saved simulator states. None of that carries over directly
(different robot and simulator, a free tool that must be grasped, no state save / restore in Isaac Gym), so the task
definitions are kept and the environment, measurements and calibration are rebuilt here.

**Base.** The DexToolBench Isaac Gym harness (`dextoolbench/eval_isaacgym.py`): real hammer meshes (`claw_hammer`,
`mallet_hammer`), the tool starts on the table and the policy grasps it, then follows goals — the same conditions as
SimToolReal's training and deployment, already run for the released model and v2 (section 18).

**Phase 1: plate and nail** (closest to hammering). Sweep later; slice, tomato and flick not planned (weaker link to
force, hardest physics).

**Episode.**
1. The hammer lies on the table; the policy grasps and lifts it (no weld).
2. A strike reference trace (head position, tool orientation, head velocity per control step) is built: raise into a
   windup, swing down an arc, a straight run-in at constant impact speed v* through the contact point, a short
   follow-through, retract (geometry after Leo's: windup radius 0.35 m, straight run-in 8 cm).
3. The plate, or the nail in its block, is placed with its struck point at the trace's contact point. Both are fixed
   actors with a force sensor, as the table already has (`withTableForceSensor`). The nail can be driven: a prismatic
   joint held by joint friction (as Leo's 80 N friction hold), so its driven depth is a direct physical outcome.
4. Each policy receives the trace in its own way (below); the episode ends shortly after first contact, on a drop, or
   at a time limit.

**Goals per policy.**
- Released SimToolReal model (pose goals only): the trace subsampled into pose goals, advanced when within 1 cm (the
  DexToolBench protocol). A pose-only policy tends to stop at the last goal, which is the contact pose, so a second
  variant puts the last goal 2 cm beyond the surface (the strike "goes through"); both are reported.
- v4 / v4.1: the trace as the time-indexed reference with velocities (a new "external reference" mode of the timed
  task; the trace replaces the sampled blocks).

**Impact speeds v\* in 0.2–0.4 m/s**: v4.1 was trained up to 0.4 m/s (`vMax` [0.3, 0.4] at arm ×3.45); faster strikes
can be added later as an out-of-distribution set.

**Metrics** (per strike; force-type metrics are the core, since the project is about applying force):
- **Impulse** J: the fixture's contact force summed over the first steps after contact (× step time). The success
  criterion: |J − J\*| < 15% J\* (Leo's force tolerance), and for the nail the face within 1.2 cm of its axis at
  first contact.
- **Peak contact force** per control step (reported; see the limitation below).
- **Nail driven depth.**
- Contact speed along the normal vs v\*; hit location; tool orientation at contact; drops; time-outs.

**Target impulse J\*.** Leo calibrates the target force per episode with follower rollouts from saved simulator states;
Isaac Gym has no state save / restore and no IK follower for this arm. Instead: v\* is drawn per episode; every strike
of every policy logs (contact speed, J); a single impulse-vs-speed curve is fitted to all strikes pooled (impact
physics is close to linear in speed); J\* = fit(v\*). The curve is a property of the hammer, grip and fixture, not of
one policy, so pooling does not favour either; per-policy fits are reported to check that. (A scripted IK strike for
calibration is possible later.)

**Limitation: force resolution.** The simulation runs at 120 Hz (60 Hz control, 2 substeps): one step (8.3 ms) is
longer than Leo's whole impact window (6 ms), so a peak force is not resolved and depends on the step. Impulse
(force × time) is far less sensitive to that, so it is the success metric.

**Validation before evaluating policies.**
1. Measurement: drop a box of known mass onto the plate at known speeds; the measured impulse must match m·Δv (this
   checks how Isaac Gym reports contact forces with substeps). Push the nail with known forces to check the friction
   hold.
2. The strike trace: replayed kinematically (the tool moved along it without the robot), the contact point, normal
   and timing are where intended.
3. A small MIG run of the released model and v4.1 on each task before the full evaluation.

### 29.1 Measurement validation (jobs 24404593 and the rerun; `force_eval/validate_measurement.py`)

No robot; SimToolReal's physics settings; free boxes (gravity off) dropped at known speeds; the reference is the box's
momentum change m·Δv.

| Method | Result | Use? |
|---|---|---|
| Fixed plate, force sensor (as the table's), impulse = Σ F·dt | ratio to m·Δv 0.01–25, set by the speed alone (when the contact falls within a step), same at 4 substeps | no |
| Net contact force tensor | 0 with contacts not collected (SimToolReal's setting); with last-substep collection either 0 or 2× | no |
| Nail on a prismatic joint with joint "friction" | slides to the end under any push (0.5–3× the friction value) | no |
| **Force gauge**: plate on a vertical spring + damper (prismatic joint, position drive), support force from the joint state | impulse ratio **0.997–1.011** (K 900 N/m, plate 0.5 kg, critical damping; 0.98–1.05 at K 3600), 2 and 4 substeps alike | **yes** |
| **Nail held by a force-limited velocity drive** (target 0, damping 1e4, force limit F_hold) | holds below F_hold (≤ 1 mm creep), slides above, stays after release; a 0.5 kg box at 0.2/0.3/0.4 m/s drives it 1.2/2.7/6.2 mm at F_hold 5 N, 0.02/0.46/1.24 mm at 20 N, not at all at 80 N | **yes** |

Gauge impulse: J = −K·Σx·Δt − C·(x_end − x_start). The damper's impulse is exactly C times the displacement, so it
is computed, not sampled; summing the sampled damper force instead gave ratios 0.78–1.30, because the damper force
jumps at impact and 60 Hz samples catch a random share of the jump (reproduced with a continuous-time model of the
plate). Peak force on the gauge: the spring force K·|x| at maximum compression (smooth, so well sampled).

Consequences for the evaluation: the plate is the force gauge (K 900 N/m); the nail is a nail on the same kind of
joint with a force-limited velocity drive, with F_hold chosen for the strike energies here (~5–20 N; Leo's 80 N
belongs to his heavier, faster strikes), and its driven depth is reported along with the impulse.

### 29.2 Strike traces and the robot-free replay (`force_eval/strike.py`, `replay_strike.py`)

**Geometry** (from the meshes and the human swing_down demos): the handle runs along the object x axis, the head is
at the +x end, its −y end is the face (at every demo swing bottom the object y axis points up). Head point tracked by
the timed task (`head_offset`): (0.126, 0, 0) claw, (0.207, 0, 0) mallet; face center (0.126, −0.038, 0) and
(0.207, −0.046, 0). The demo swing bottoms (claw goals 22/27/33, mallet 22/29): mean face position (−0.221, 0.043,
0.603) and (−0.221, 0.032, 0.595) — the default contact point P, with the fixture under it — and the mean horizontal
handle direction, which with the face pointing straight down gives the strike orientation. (Those bottoms are ~1 cm
above the DexToolBench nail's top and ~6 cm beside it: the demos do not hit the nail.)

**Trace** (`make_strike`): hold the top pose 1 s (head raised, tilted back 25° about the face point); the face moves
straight down, accelerating at 3 m/s² to v\* while the tilt eases to 0; the last 6 cm before P at v\* without rotation;
2 cm past P, then decelerate. For 0.3 m/s the top is 7.5 cm above P and contact is at 1.30 s. Pose goals for pose-only
policies (`pose_goals`): the top pose, then poses ~3 cm apart (larger of face and origin travel; DexToolBench hammer
goals are ~4 cm apart), ending at the contact pose or 2 cm past it. Tests: `finetune_velocity/tests/test_strike.py`. (Superseded in 29.3: no tilt, the strike is a pure translation, and the pose goals are spaced by the
largest motion of any hammer point.)

**Replay** (job on MIG, no robot): each hammer in the strike orientation, 1 cm above P, moving down at v\* (free,
gravity off):

| hammer | mass | v\* | m·Δv | gauge J | ratio | gauge peak force | face at first contact |
|---|---|---|---|---|---|---|---|
| claw | 0.048 kg | 0.2 / 0.3 / 0.4 | 0.0099 / 0.0149 / 0.0192 | 0.0099 / 0.0150 / 0.0192 | 1.005 / 1.004 / 0.998 | 0.10 / 0.15 / 0.20 N | ≤ 0.1 mm from P in xy, 1.1–1.3 mm above |
| mallet | 0.333 kg | 0.2 / 0.3 / 0.4 | 0.0295 / 0.0504 / 0.0646 | 0.0299 / 0.0515 / 0.0646 | 1.014 / 1.022 / 1.001 | 0.42 / 0.61 / 0.83 N | ≤ 0.2 mm in xy, 1.6–1.7 mm above |

Nail driven depth (mm) at hold force 2 / 5 / 10 / 20 N: claw 0 at every speed and hold; mallet 0.50 / 0 / 0 / 0 at
0.2 m/s, 1.01 / 0.22 / 0 / 0 at 0.3, 1.76 / 0.32 / 0.01 / 0.01 at 0.4.

Findings: the face hits first, at P (the 1–2 mm height is the contact offset and the step at which contact is
detected); the gauge reads the real hammers' impulses within 2%. The claw hammer is the 3D-printed toy of the
DexToolBench set (48 g): free-flying at these speeds it carries 0.01–0.02 N·s and does not move a nail even at 2 N.
The mallet (333 g) carries ~3× more and drives the nail at 2 N (and slightly at 5 N). A held hammer is pushed by the
arm as well, so the policies' strikes will carry more than these free-flight numbers.

### 29.3 The evaluation run: ten problems found in the first runs, the fixes, and the full run

`force_eval/run_strike_eval.py` (runner), `force_eval/strike_eval_lib.py` (goals, reference, metrics; numpy),
`isaacgymenvs/tasks/simtoolreal/strike_eval_env.py` (the two evaluation task classes),
`force_eval/summarize_strike_eval.py` (tables and scores), job `slurm/11_strike_eval_mig.sbatch`.

**Episode.** As DexToolBench's evaluation (the environment is built by `eval_isaacgym.py`'s own `build_overrides`: same
table, start pose, noise and perturbation settings, success rule 1.5 cm on fixed-size keypoints), plus a fixture under
the contact point P and 32 envs. Goals: the lift pose (DexToolBench swing_down's first goal) → approach goals → the top
pose, face down, straight above P (7–9 cm, depending on v\*) → the strike. Released model: pose goals along the strike,
the last one at the contact pose, or 2 cm past it (`--beyond 0.02`). v4 / v4.1: the top pose is the set pose of a
block whose time-indexed reference is the strike: accelerate at 3 m/s² to v\*, the last 6 cm at v\*, 2 cm past P,
stop. 30 s per episode.

**Problems found in the first runs (jobs up to 24412251), and the fixes:**

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | The fixture's joint made the observation one entry longer (141 vs 140) | crash at the first step | `prev_action_targets` = the robot's 29 joints only (`env.py`; unchanged for training) |
| 2 | The 16-cm plate reached the hammer lying on the table | contact before the strike in 100% of envs | 10-cm plate; the lift goal first |
| 3 | The statistics cut every run at the first reached goal: the env zeroes `progress_buf` at each reached goal (per-goal timeout), and the runner took a drop of `progress_buf` for the end of the episode | "goals reached 0", "1.5 cm short of the lift goal" in every run, while the progress line showed the top pose reached; a 6-variant bisect job chased this | the episode ends at the first `reset_buf` |
| 4 | Lift pose → top pose in one jump (17 cm): the released policy swung the head low and hit the plate's edge | contact before the strike in 50–75% of envs, first contact with the face 8 cm from P at plate height | approach goals: up 10 cm, across, down; no hammer point moves more than 3 cm between goals; ≥ 5 cm from the fixture along the whole path, also between goals (test with the collision meshes: 8.5 cm minimum) |
| 5 | v4 / v4.1 would never have started the strike: `SimToolRealVelocity` turns its goal logic off when fixed goal states are given (`vel_enabled` False, meant for DexToolBench), so the top pose fell back to a plain goal | code review (not run yet) | turned back on in the evaluation class |
| 6 | DexToolBench's fixed goals wrap around to goal 0 and the episode ends after the last goal, so the impulse windows after a contact at the last goal could include the reset | code review | the goal index stops at the last goal; reaching it does not end the episode |
| 7 | The top pose tilted the head back 25° and unwound the tilt during the acceleration: at 0.2 m/s that took 0.07 s (~10 rad/s) and the head reached 0.41 m/s | offline check of the reference | the strike is a pure translation; the head never exceeds v\* (≤ 0.4 m/s, v4.1's training range) |
| 8 | The nail's shaft (6.4 cm) reached the table top under P, which would have stopped the nail | geometry (P is 6.5 cm above the table) | the shaft is visual only; the hammer only touches the head |
| 9 | The contact speed came from the root state's velocity, which may refer to the center of mass | — | finite difference of the face position over the step before contact (the state value is still logged) |
| 10 | With DexToolBench's own goals in DexToolBench's environment, the runner reached 2–4 of 36 goals in 15 s, while `eval_isaacgym.py` reports 100% in 11.2 s | bisect job 24412250 (variants A–F all 2–6 of 36) | no configuration difference found by reading the code; the runner now builds the environment with `eval_isaacgym.py`'s `build_overrides` and starts the episode the same way (zero step, policy reset, zero step); the job's `CHECK=1` step runs both on mallet swing_down and compares them step by step (`trace_dtb.py`, `compare_traces.py`): they must agree before the strike numbers count |

**Metrics per env** (`strike_eval_lib.env_metrics`): lifted, reached the top pose (the strike started), contact
after the start, contact before it, dropped after the start; at the first contact: the face's normal speed v_c, the
face's offset from P, the tilt; gauge impulse J50 / J100 / J300 (3 / 6 / 18 steps from contact), peak force (100 ms),
sustained push (0.2–0.5 s); nail depth at 50 ms, 100 ms and 0.5 s.

**Scores** (`summarize_strike_eval.py`): per policy, whether v_c follows v\* (slope of v_c on v\*: 1 = follows,
0 = ignores) and the median |v_c − v\*| / v\*; one impulse–speed curve per hammer and fixture, J100 = a·v_c + b, fitted
to all strikes of all policies pooled; target J\*(v\*) = a·v\* + b; a strike succeeds within 15% of J\* (for the nail:
the depth at 100 ms against the depth–speed curve, and the face within 1.2 cm of the nail). Success rates are over all
envs (no strike = failure) and over strikes. The nail is scored at 100 ms because a push above the 2 N hold keeps
driving it afterwards.

**Offline checks** (`python finetune_velocity/tests/test_strike.py`, 7 tests): strike geometry and speeds, approach
clearance with the collision meshes, the face is the first and lowest point at contact over the plate, goal lists and
the timed reference, the metrics on a made-up episode (contact step, finite-difference speed, impulse, early contact,
reset before contact, timed start).

**Run** (three MIG jobs; the released model with the check and the 2-cm variant):
```bash
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02,CHECK=1 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval   # after all three: tables and scores
```

### 29.4 First full run, and measuring the strike rather than the pressing

**First full run** (jobs 24412699-701, `evals/strike_eval`; 32 envs per run, 30 s). The check passed: DexToolBench's own
evaluation and the runner both reached 36 of 36 goals on mallet swing_down, at nearly the same steps (130 / 132,
...), so the earlier 2-4 of 36 came from the old runner's start sequence or episode length. In every run, all envs
lifted the hammer, reached the top pose and struck; none touched the fixture before the strike.

Contact speed v_c (median, m/s) against the commanded v\* (force gauge):

| policy | claw 0.2 / 0.3 / 0.4 | mallet 0.2 / 0.3 / 0.4 | slope of v_c on v\* (claw / mallet) | median \|v_c − v\*\| / v\* |
|---|---|---|---|---|
| released | 0.019 / 0.020 / 0.020 | 0.131 / 0.093 / 0.121 | −0.02 / −0.08 | 0.66-0.93 |
| released, last goal 2 cm past the surface | – | 0.118 / 0.144 / 0.185 | – / 0.33 | 0.51 |
| v4 | 0.196 / 0.307 / 0.370 | 0.227 / 0.311 / 0.340 | **0.94** / 0.59 | **0.06-0.11** |
| v4.1 | 0.143 / 0.243 / 0.322 | 0.216 / 0.246 / 0.311 | 0.91 / 0.43 | 0.17-0.21 |

The timed policies arrive at the commanded speed (v4 more accurately than v4.1); the released model does not: with
the claw it sets the hammer down at 0.02 m/s whatever is commanded. The gauge impulse over 100 ms grows with v\* for
v4 (mallet 0.69 → 0.87 → 0.96 N·s) and v4.1 (0.38 → 0.53 → 0.62), not for the released model (0.35 → 0.32 → 0.28).

**What these numbers did not measure.** The impulse was 0.3-0.96 N·s, while the mallet's own momentum at 0.3 m/s is
0.05 N·s (free-flight replay, 29.2): after contact the policies keep pressing (sustained push 0.2-0.5 s after contact:
released ~3 N, v4.1 ~10 N, v4 ~12 N, because their reference ends 3.5 cm below the surface), and over 100 ms the push
dominates. So:
- the score of the first run (a strike succeeds within 15% of a target impulse from one impulse-speed line fitted to
  all policies' strikes) was not meaningful: the line mixes the policies' pushes (R² 0.44 for the mallet);
- the nail, held with 2 N, was pushed in (v4: 19-29 mm within 100 ms, 30 mm, the joint limit, at 0.5 s);
- the timed policies lost the hammer after the strike in many envs (gauge: v4 66-100%, v4.1 28-100%; released 0,
  with the 2-cm goal ~50%), probably while pressing.

A fixed "go 2 cm past the surface" target alone does not fix this: it still asks for pressing. A real strike arrives
fast and is stopped by what it hits, without being pressed afterwards. The reference cannot simply stop at the surface,
though: the timed policies see the reference 0.1 / 0.25 / 0.5 s ahead and would slow down before contact to stop there,
i.e. place the hammer (they were trained to follow references that slow down smoothly). So the reference still goes
through the surface (as in Leo's tasks), and the measures separate the strike from the pressing:

1. **The strike from the hammer's motion** (independent of the fixture and of anything after contact): the contact
   speed v_c and its error against v\*; **kept**, the share of the approach's peak speed (last 5 cm) still there at
   contact, ~1 for a strike, small when the hammer is slowed down and placed; the hammer's momentum at contact m·v_c.
2. **Gauge: impact and push separated** (`strike_eval_lib.impact_push_split`): push = the mean support force 100-200 ms
   after contact (the plate's response to the impact has died out, time constant 24 ms); impact impulse = J100 minus
   what that steady push alone would read over the same steps (spring term plus the damper's C·|x_ss| for moving the
   plate down to the push's deflection). Checked without the robot by `validate_split.py` (job 12): the same hammer
   strikes with no push, 5 N or 12 N added at contact, or 12 N ramped over 0.1 s; the impact impulse must match the
   no-push J100. A push that builds up slowly makes it subtract somewhat too much; the job reports by how much.
3. **Nail held with 20 N**, above what the arms keep pressing with (≤ 13 N), so pressing alone cannot drive it, as with
   a real nail; only an impact can. `validate_split.py` also reports which hold forces a strike at 0.2-0.4 m/s drives
   at all (hammer mass x1, and x5 standing in for the arm behind a held hammer).
4. **The same "through" for all**: the timed reference now decelerates from contact and stops 2 cm past the surface,
   where the released model's last goal is with `--beyond 0.02` (it was 3.5-4.7 cm). The released model also runs with
   its last goal at the surface (`--beyond 0`).
5. **Scores** (`summarize_strike_eval.py`): per policy, the slope of v_c on v\*, the median speed error and kept, the
   share of strikes that kept ≥ 0.8 of their speed, the slope of the impact impulse (or the nail depth) on v\*, the
   spread of the impact impulse at one v\* (coefficient of variation), and the speed-accurate strike rate over all envs
   (struck, kept ≥ 0.8, |v_c − v\*| ≤ 15% v\*; nail: face within 1.2 cm of it). The pooled-line score is gone.
   Every env also stores the fixture and face traces around its contact, so other measures can be computed later
   without running again.

**Limitation.** The policies were trained up to 0.4 m/s; real hammering is ~2-5 m/s. At 0.3 m/s the mallet carries
~0.015 J, about the work of pressing 12 N over 1 mm, so in this speed range a strike and a press are physically close.
The cleanest evidence is therefore (1): whether a policy arrives at the commanded speed without slowing down. Testing
forceful hammering needs higher training speeds (a later training change).

**Run** (all four can be submitted together; the evaluations store their traces, so the impact measure can be redone
offline if job 12 asks for a change):
```bash
sbatch finetune_velocity/slurm/12_force_split_mig.sbatch
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval2
```

### 29.5 Second run: the impact cannot be read from the fixtures; contact seen from the hammer

**Second run** (jobs 24414844-46, `evals/strike_eval2`, with the changes of 29.4). Findings:

1. **The impact/push split failed**: the "impact impulse" came out negative in every run (−0.03 to −0.62 N·s). The
   arm's push builds up over the first 0.1 s, so subtracting the steady push from contact on removes far more than the
   push actually contributed. Behind this is a physical fact: the hammer's own momentum at contact, m·v_c, is
   0.001-0.015 N·s (claw) and 0.03-0.14 N·s (mallet), while the press after contact delivers 0.4-0.8 N·s within
   100 ms. At 0.2-0.4 m/s the impact is a small part of any fixture reading, and a soft gauge sampled at 60 Hz cannot
   separate it. The split, and its check without the robot (`validate_split.py`, job 24414843, which also crashed on
   a case whose contact moved the plate less than the 0.2-mm threshold), were removed.
2. **The 20-N nail did not stop the pressing**: v4 drove it 5-14 mm within 0.5 s. Against a rigid obstacle the
   tracking error stays large, and the timed policies press with more than 20 N (on the yielding gauge they settle
   at ~8 N).
3. **Contact was seen too late where the fixture barely moves**: contact counted only once the fixture moved 0.2 mm
   (0.18 N on the gauge; 20 N on the nail). On the nail, and for light touches on the gauge (claw hammer, placed
   hammers), the contact step came only once the arm pressed hard, after the hammer had stopped: e.g. v4 and v4.1 on
   the nail "arrived" at 0.001-0.02 m/s (kept 0.0-0.06), while on the gauge the same policies arrived at 0.2-0.4 m/s.
   So the nail rows and the claw rows of this run are not valid.

Valid in this run, with heavy strikes that move the plate at once (mallet on the gauge):

| policy | contact speed v_c at v\* 0.2 / 0.3 / 0.4 | slope of v_c on v\* | median \|v_c − v\*\| / v\* | m·v_c (N·s) | push (N) | dropped |
|---|---|---|---|---|---|---|
| released | 0.129 / 0.095 / 0.112 | −0.08 | 0.67 | 0.03-0.04 | 3.0-3.7 | 0 |
| released, last goal 2 cm past | 0.124 / 0.156 / 0.176 | 0.29 | 0.48 | 0.04-0.06 | 5.5-6.2 | 0.41-0.50 (9-11 s after contact) |
| v4 | 0.212 / 0.279 / 0.292 | 0.34 | 0.15 | 0.07-0.10 | 7.6-8.4 | 0-0.09 |
| v4.1 | 0.212 / 0.317 / 0.420 | **1.02** | **0.09** | 0.07-0.14 | 4.8-6.0 | 0 |

With the reference now stopping 2 cm past the surface for all, v4.1 strikes the mallet at the commanded speed across
the whole range (errors 7-10%), v4 saturates near 0.29 m/s, and the released model stays at ~0.1 m/s whatever is
commanded. The hammer drops seen in the first run were mostly long after the strike (v4 claw: ~2.1 s after contact;
released with the 2-cm goal: 9-11 s), not part of it.

**Changes for the third run:**
- **Contact from the hammer's geometry** (`strike_eval_lib.env_metrics`): a contact begins at the first step after
  the start where a collision-mesh vertex of the hammer over the fixture's struck part, or the face (as a disk, for
  the nail head, which is smaller than the face and lies between the mesh's rim vertices), comes within 2 mm of the
  fixture's top, or the fixture moves; a contact already going on before the start does not count. The contact speed
  is the face's speed over the step before that. Tested with contacts that do not move the fixture (gauge and nail).
- **The strike is scored from the hammer's motion only**: contact speed against v\*, the speed kept from the
  approach, and the momentum m·v_c (the impulse the hammer alone delivers when the surface stops it). Speed-accurate
  strike = struck with |v_c − v\*| ≤ 15% v\* (nail: face within 1.2 cm). "Kept" is reported but not required:
  v4.1 hits the mallet within 7-10% of v\* yet keeps only 0.66-0.81 of its approach peak, because it overshoots on the
  way down and slows to v\* before contact.
- **Pressing is reported separately**: gauge push 100-200 ms after contact, J100; nail depth (mostly pressing).
- The force-related measure the project can defend at these speeds is the hammer's momentum at contact (and the
  contact speed that sets it). A measurable impact on a fixture needs strikes several times faster than the 0.4 m/s
  the policies were trained for.

**Run:**
```bash
sbatch --export=ALL,POLICY=released,CONFIG=pretrained_policy/config.yaml,CKPT=pretrained_policy/model.pth,BEYOND=0.02 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v4,RUN=48_timed_a100_bounds,EPOCH=3500 finetune_velocity/slurm/11_strike_eval_mig.sbatch
sbatch --export=ALL,POLICY=v41,RUN=52_v41_a100,EPOCH=2250 finetune_velocity/slurm/11_strike_eval_mig.sbatch
python finetune_velocity/force_eval/summarize_strike_eval.py evals/strike_eval3
```

### 29.6 Third run: results

Jobs 24415029-31, `evals/strike_eval3` (contact seen from the hammer's geometry, 29.5); 32 envs per run, 33 runs.
Every env of every run lifted the hammer, reached the top pose and struck; none touched the fixture before the strike.

**Contact speed v_c** (median, m/s) at v\* = 0.2 / 0.3 / 0.4, force gauge:

| policy | claw | mallet |
|---|---|---|
| released | 0.046 / 0.043 / 0.029 | 0.140 / 0.089 / 0.128 |
| released, last goal 2 cm past the surface | – | 0.110 / 0.161 / 0.191 |
| v4 | 0.194 / 0.303 / 0.340 | 0.217 / 0.282 / 0.292 |
| v4.1 | 0.152 / 0.246 / 0.311 | 0.227 / 0.321 / 0.436 |

(the nail runs give the same speeds within 0.01 m/s.)

**Per policy** (all three speeds pooled):

| policy | hammer | slope of v_c on v\* | median \|v_c − v\*\| / v\* | median kept | momentum at contact (N·s) | speed-accurate strikes | push after contact (N) | face offset from the nail (cm) |
|---|---|---|---|---|---|---|---|---|
| released | claw | −0.09 | 0.87 | 0.28 | 0.001-0.002 | 0.00 | 0.2 | – |
| released | mallet | −0.12 | 0.65 | 0.64 | 0.03-0.05 | 0.04 | 3.0 | 0.7 |
| released, +2 cm | mallet | 0.46 | 0.47 | 0.84 | 0.04-0.06 | 0.02 | 5.9 | 0.4-0.6 |
| v4 | claw | 0.74 | **0.06** | 0.91 | 0.009-0.016 | **0.81** | 7.4 | – |
| v4 | mallet | 0.36 | 0.13 | 0.75 | 0.07-0.10 | 0.56 | 7.9 | 1.7-1.9 |
| v4.1 | claw | 0.79 | 0.21 | 0.70 | 0.007-0.015 | 0.08 | 3.8 | – |
| v4.1 | mallet | **0.95** | 0.10 | 0.77 | **0.08 → 0.11 → 0.15** | **0.69** | 5.4 | 1.6-1.8 |

(speed-accurate strike: struck with |v_c − v\*| ≤ 15% v\*, gauge runs.)

**Conclusions.**
1. **Velocity information makes the strike speed controllable.** Both timed policies arrive at the commanded speed
   (v4.1 with the mallet: slope 0.95, error 10%; v4 with the claw: slope 0.74, error 6%); the released model ignores
   the command (slopes −0.12 to −0.09) and arrives at ~0.1 m/s with the mallet and ~0.04 m/s with the claw, i.e. it
   places the hammer. With its last goal 2 cm past the surface it arrives a little faster (0.11-0.19 m/s, slope 0.46)
   but still at half the commanded speed.
2. **The hammer's momentum at contact follows the command** for v4.1 (mallet 0.08 → 0.11 → 0.15 N·s, 2-4× the released
   model's 0.03-0.05). This is the force-related measure that holds at these speeds (29.5).
3. **v4 and v4.1 differ by hammer:** v4 tracks the light claw best (6% error) but saturates near 0.29 m/s with the
   333-g mallet; v4.1 tracks the mallet over the whole range but is ~20% slow with the claw.
4. **Aim is the timed policies' weakness:** their face lands 1.6-1.9 cm from the target, the released model's
   0.4-0.7 cm. On the nail none meets Leo's 1.2-cm tolerance, so no nail strike counts as accurate for them.
5. **At 0.2-0.4 m/s no fixture shows the impact itself.** The 20-N nail moved ≤ 0.1 mm within 100 ms of any strike;
   v4 later pressed it in by 3-6 mm (it presses with more than 20 N against a rigid obstacle). On the gauge, the
   reading within 100 ms is dominated by the press after contact (v4 ~8 N, v4.1 ~5 N, released ~3 N).
6. **Drops happen long after the strike** (v4 with the claw: 72-97% of envs, ~2.2 s after contact; released with the
   2-cm goal: 41-53%, 9-11 s after); v4.1 almost never drops the hammer on the gauge.

**What would test forceful hammering:** strikes several times faster (training beyond 0.4 m/s, arm speed permitting),
and better aim at contact (a tighter position term near contact, or the pose error weighted more in the last part of
a block).

## 30. DexToolBench for v4 and v4.1 (no forgetting of ordinary tool use)

Jobs 24415132-33, `evals/ft_v4`, `evals/ft_v41` (24 object/task pairs × 10 episodes, as section 18; static pose goals
only). The timed policies run with `--fixed-level 1.0`, which `run_dextoolbench_eval.py` now applies to
`task.env.trajectory.curriculum` for `SimToolRealTrajectory*` configs; their arm runs at ×3.45 at every level, and
with fixed goals every goal is a plain static goal (`vel_enabled` is off). The released model and v2 are the runs of
section 18 (the same evaluation code; the parity check of 29.6 confirmed the harness).

| Category | released | v2 | v4 | v4.1 |
|---|---|---|---|---|
| hammer | 98.7% | 100.0% | 100.0% | 100.0% |
| spatula | 93.6% | 86.3% | 83.0% | 79.7% |
| eraser | 88.4% | 100.0% | 100.0% | 100.0% |
| screwdriver | 89.2% | 94.0% | 91.5% | 98.7% |
| marker | 100.0% | 95.6% | 100.0% | 100.0% |
| brush | 84.4% | 96.4% | 100.0% | 100.0% |
| **overall** | **92.4%** | **95.4%** | **95.7%** | **96.4%** |

- **No forgetting; slightly better overall.** v4 95.7% and v4.1 96.4% against 92.4% for the released model. Hammer,
  eraser, marker and brush are at 100% for both; the gains over the released model are in brush (84 → 100%) and
  eraser (88 → 100%), as with v2.
- **Spatula is the one category that drops** (93.6% → 83.0% / 79.7%), from single pairs that swing between
  versions: flat_spatula flip_over 77.8% (released) → 45.3% (v2) → 32.0% (v4) → 100% (v4.1), and flat_spatula
  serve_plate 100% → 100% → 100% → **18.8% (v4.1)**. With 10 episodes per pair, single pairs are noisy, but 18.8% is
  a consistent failure worth a look (e.g. a goal orientation v4.1 does not reach) before relying on v4.1 for spatula
  tasks. Also short_screwdriver spin_vertical: 68.0% for v4 (87-100% for the others).
- Caveat as in section 18: each model runs at its own operating point (released ×1, v2 ×1.95, v4 / v4.1 ×3.45 arm
  speed), so this compares the models as they would be used, not one policy under different conditions.
- Together with section 29.6: velocity training made the strike speed controllable (v4.1: contact speed follows the
  command with slope 0.95) without costing ordinary pose-goal tool use.


## 31. v4.2: weighting the speed changes, more of them, and less arm exploration (design; pilot job 12)

**Why.** Abrupt deceleration is the capability the project needs, and no version has improved it: at level 1 the
decelerating velocity error stayed at 0.139-0.140 m/s, twice the steady error (sec. 28). Three reasons, each with a
change, plus the training-speed problem of v4.1:

1. **Decelerating steps carry ~3% of the tracking reward** (shares 0.03 / 0.94 / 0.03 in every play log), so getting
   them right barely changes the return. **Change 1, phase weighting:** moving steps whose reference accelerates or
   decelerates (|a_ref| > 1 m/s² along the path) and the 9 control steps (0.15 s) after such a phase pay
   5 × the tracking reward. The settle window covers what follows a speed change: the overshoot after speeding up
   (v4.1's strikes overshoot on the way down and slow to v\* before contact, keeping only 0.66-0.81 of their approach
   peak, sec. 29.6) and the lag after slowing down.
2. **Each block changes speed only at its start and end**, so even with abrupt ramps a block spends most of its time
   cruising. **Change 2, speed changes inside blocks:** a share of blocks (0.5 at level 0 → 0.75 at level 1) gets
   1..2 (level 0) to 1..4 (level 1) events between the start and end ramps. An event is a change of plateau,
   alternately to a slow one ([0.3, 0.55] × the block's peak speed) and a fast one ([0.75, 1] × peak), or (15% → 35% of
   events) a stop and go: down to 0.03-0.08 m/s, on for 0-2 cm, then up again. Every transition is a quintic
   smoothstep within the block's acceleration limit a_max (3 → 6 m/s²); with probability abruptFrac (0 → 0.5) it is
   exactly as steep as a_max allows, otherwise up to 2.5 × longer. Blocks with events draw their start / end ramps
   0.6 × as long (never below the shortest ramps), to leave room.
3. **The arm explores with σ ≈ 1.3**, wider than the action range, and training never changed it (entropy constant
   at 48.9). Tracking a fast speed change needs precise arm actions; with this noise most sampled actions near a
   change are wrong. **Change 3:** at the start, the learned log-std of the 7 arm actions is lowered to log 0.5 in all
   6 SAPG rows (`--arm-sigma 0.5`); the hand's exploration, the means and the critic stay as they were. PPO can raise
   it again if that pays.
4. **Training speed:** v4.1 trained at half v4's speed (348 vs 700 epochs/h on the A100) because each reset batch calls
   the sampler once per level group (11 groups at grid 0.1). **Change 4:** level grid 0.25 (5 groups), and L_max = 1
   from the start (v4.1 already reached it; blocks still draw their level in [0, 1]).

**What the sampler change does** (CPU tests `test_speed_change_profile`, `test_speed_changes_in_blocks`, v4.2
settings, 1500 set poses):

| | level 0 | level 1 |
|---|---|---|
| feasible blocks (without changes) | 0.90 (0.90) | 0.88 (0.88) |
| blocks with events, events per block | 0.49, 0.65 | 0.74, 1.75 |
| blocks with a stop and go | 0.05 | 0.36 |
| time with \|a_ref\| > 1 m/s² (without changes) | 0.062 (0.059) | 0.075 (0.048) |
| time weighted 5 × (transient + 0.15 s after; without changes) | 0.15 (0.13) | 0.20 (0.12) |
| block duration, mean | 2.1 s (2.1 s) | 3.4 s (3.0 s) |

A speed change at these accelerations lasts only ~0.05-0.1 s, so the share of transient time grows less than the
number of changes; the settle windows and the 5 × weight are what move the reward: at level 1 the weighted steps
(20% of moving time) carry roughly half of the tracking reward (v4.1: ~6% of the time, ~6% of the reward). Every
transition stays within a_max (|d(v²)/ds| ≤ 2 a_max at every waypoint, tested), and the waypoint schedule is
unchanged otherwise.

**Settings** (`finetune_velocity/trajectory_v42.yaml`, merged over `trajectory.yaml` by
`launch_from_pretrained.py --trajectory-config`). In `trajectory.yaml` every new key is off (`phaseWeight` 1,
`speedChangeProb` 0), and with them off the sampler draws exactly the same random numbers as before, so v4.1 and
earlier runs are reproduced without the file.

| key | v4.2 | meaning |
|---|---|---|
| `timed.phaseWeight` | 5.0 | weight of transient and settle steps in the tracking reward |
| `timed.phaseAccel` | 1.0 m/s² | \|a_ref\| above which a step is transient (as the phase statistics) |
| `timed.settleSteps` | 9 | control steps after a transient phase that are still weighted |
| `speedChangeProb` | [0.5, 0.75] | share of blocks with events (level 0, level 1) |
| `speedChangeMax` | [2, 4] | events per block at most |
| `nearStopFrac` | [0.15, 0.35] | share of events that are stop and go |
| `speedChangeLow` | 0.3 | slow plateaus in [0.3, 0.55] × peak |
| `nearStopSpeed`, `nearStopDwell` | [0.03, 0.08] m/s, [0, 0.02] m | stop-and-go speed and length |
| `curriculum.initLevel`, `levelGrid` | 1.0, 0.25 | change 4 |
| `--arm-sigma` (launcher) | 0.5 | change 3; writes `<checkpoint>_armsigma0.5.pth` next to the start checkpoint and logs the arm std per SAPG row before / after |

**Code.** `trajectory_goals.speed_change_profile` (events; returns the speed factor along the path) and
`phase_window` (transient / settle bookkeeping), both tested on the CPU; `sample_motion_chunks` multiplies the speed
window by the factor and returns `n_changes`; `SimToolRealTrajectory._traj_params_at` passes the new ranges;
`SimToolRealTrajectoryTimed.compute_kuka_reward` computes a_ref at the centre of the head-velocity window (the time
v_ref is taken at) and weights `r_track`; `launch_from_pretrained.py` has `--trajectory-config` and `--arm-sigma`;
`6_train_traj_a100.sbatch` takes `TRAJCFG`, `ARMSIGMA` and `EPOCHS`.

**New statistics** (training and play logs, end of each `[trajectory] step` line; `summarize_play.py` reads them):
`weighted share` (moving steps weighted by phaseWeight), `settle share` and its `|dv|`, `speed err after accel` /
`after decel` (signed (|v| along v_ref − |v_ref|) / |v_ref| in the settle window: > 0 after speeding up = overshoot,
> 0 after slowing down = still too fast), `blocks with speed changes` (share, events per block). The existing
accel / steady / decel phase statistics are unchanged (they now include the decelerations inside blocks).

**Pilot** (`slurm/12_pilot_v42_mig.sbatch`, one MIG job, ~3.5-5 h): CPU tests (stop on failure) → 2000 epochs from
v4.1 epoch 2250 with all four changes (768 envs, NODR, bounds fix; the first 20 epochs train only the critic, so the
first lines show v4.1 on the v4.2 blocks) → deterministic play at fixed level 1 for 22 min each (including start-up): the pilot's last
checkpoint and v4.1, each on v4.1's blocks (the comparison of sec. 28) and on v4.2's blocks → play summaries.

What to compare (v4.1 → v4.2 pilot, deterministic play, level 1, v4.1's blocks): decelerating |dv| 0.139 m/s → aim
≤ 0.10; lost rate 0.37 → not worse; static success 0.93 → not much worse. On v4.2's blocks: settle |dv| and the speed
errors after accelerating / decelerating, both policies. A 2000-epoch MIG pilot is small (sec. 25), so a clear drop
in the decelerating error is a go for the A100 run; no change is not yet a no-go. If tracking gets worse, the four
changes are separable: `phaseWeight` 1 or `speedChangeProb` 0 in an overlay, or `ARMSIGMA=` (empty) for the
checkpoint's own σ. Level 0 (track success 0.80) and the force evaluation (sec. 29.6) are checked on the A100 run.

### 31.1 Pilot result (`60_v42_pilot`, job 24415746) and the ablations

Completed in 3 h 30 min: 18 tests passed; arm std per SAPG row 1.98 / 1.62 / 1.28 / 0.95 / 0.87 / 0.88 → 0.5 (the
hand's std is 9.3 on average, far wider than the action range: during training the fingers act almost at random;
not changed). The `SetCameraLocation` errors in the log are harmless (no cameras on the compute nodes).

Deterministic play at level 1 (22 min each, 384 envs):

| | v4.1, v4.1's blocks | v4.2 pilot, v4.1's blocks | v4.1, v4.2's blocks | v4.2 pilot, v4.2's blocks |
|---|---|---|---|---|
| decelerating \|dv\| (m/s) | 0.139 | **0.130** | 0.110 | 0.109 |
| accelerating / steady \|dv\| | 0.072 / 0.072 | 0.075 / 0.072 | 0.069 / 0.066 | 0.071 / 0.068 |
| lost rate | 0.373 | 0.382 | **0.283** | **0.359** |
| static success | 0.935 | 0.914 | 0.932 | 0.899 |
| failed blocks | 10.0% | 11.5% | 9.9% | 15.1% |
| d | 2.71 cm | 2.61 cm | 2.49 cm | 2.49 cm |
| settle-window \|dv\| | 0.119 | 0.122 | 0.095 | 0.100 |
| speed error after decelerating / accelerating | +0.33 / −0.08 | +0.26 / −0.14 | +0.07 / −0.09 | +0.09 / −0.13 |

1. **The target was missed:** the decelerating error on v4.1's blocks fell only from 0.139 to 0.130 m/s (target ≤ 0.10).
   v4.1 reproduced its section-28 numbers exactly (0.139, lost 0.373), so the play comparison itself is sound.
2. **The hard part is the stop at the end of a block.** On v4.2's blocks, whose decelerations are mostly changes
   between plateaus inside the block, v4.1 already has 0.110. The 0.139 comes from the abrupt stop to rest at the end
   (the strike-like case); there the pilot is a little better (0.130, and +0.33 → +0.26 still too fast just after).
3. **After speeding up the policies lag rather than overshoot** (−0.08 for v4.1, −0.14 for the pilot): the overshoot
   hypothesis from the strikes (sec. 29.6) does not hold for these blocks.
4. **Robustness got worse on the pilot's own training blocks** (lost 0.28 → 0.36, failed 9.9 → 15.1%, static
   0.93 → 0.90). v4.1's smoke test showed a similar transitional loss that longer training recovered (sec. 28), but
   with four changes at once the cause cannot be told.
5. Training statistics hardly moved in 2000 epochs (track success ~0.2, hard decelerating |dv| 0.11-0.15).

**Ablations** (one MIG job each, run at the same time; each leaves one change out of v4.2, the rest as the pilot;
the two v4.1 plays are skipped with `SKIPBASE=1`, their numbers are those above). An ablation override goes to
training only (`EXTRA`); play always runs on the full v4.2 blocks, so the four runs are compared on the same blocks:

| run | left out | how |
|---|---|---|
| `61_v42_keepsigma` | arm σ 0.5 (keeps the checkpoint's σ) | `ARMSIGMA=none` |
| `62_v42_noweight` | phase weighting | `EXTRA=task.env.trajectory.timed.phaseWeight=1.0` |
| `63_v42_nochanges` | speed changes inside blocks | `EXTRA=task.env.trajectory.speedChangeProb=0.0` |

Reading them against the pilot: the change whose removal brings the lost rate on v4.2's blocks back near 0.28 caused
the loss of robustness; the change whose removal takes the decelerating error on v4.1's blocks back to 0.139 gave
the improvement.

### 31.2 Ablation results (jobs 24423785-87) and the control run

All three completed (2 h 17-24 min), tests passed, and each left out what it should (61: no arm-σ line; 62, 63: their
override lines). Deterministic play at level 1, 22 min each (v4.1 and the full pilot from 31.1):

| | v4.1 | v4.2 pilot (all) | 61 keep σ | 62 no weighting | 63 no speed changes |
|---|---|---|---|---|---|
| *v4.1's blocks:* decelerating \|dv\| (m/s) | 0.139 | 0.130 | 0.129 | **0.135** | 0.127 |
| lost rate | 0.373 | 0.382 | 0.412 | 0.396 | 0.450 |
| static success | 0.935 | 0.914 | 0.901 | 0.901 | 0.898 |
| failed blocks | 10.0% | 11.5% | 14.5% | 14.3% | 15.6% |
| accelerating / steady \|dv\| | 0.072 / 0.072 | 0.075 / 0.072 | 0.080 / 0.074 | 0.080 / 0.075 | 0.084 / 0.075 |
| *v4.2's blocks:* decelerating \|dv\| | 0.110 | 0.109 | 0.108 | 0.118 | 0.117 |
| lost rate | **0.283** | 0.359 | 0.379 | 0.341 | 0.368 |
| static success | 0.932 | 0.899 | 0.884 | 0.911 | 0.907 |
| failed blocks | 9.9% | 15.1% | 17.6% | 13.2% | 16.2% |

1. **The small decelerating gain comes from the phase weighting**: without it the error on v4.1's blocks goes back to
   0.135 (with it 0.127-0.130 in every run). It is small (about −0.01 m/s, target −0.04).
2. **No single change explains the loss of robustness**: every run lost it, whichever change was left out (lost on
   v4.2's blocks 0.34-0.38 against v4.1's 0.28; static success 0.88-0.91 against 0.93). Leaving the weighting out
   loses the least (0.341, 0.911), leaving the arm σ at the checkpoint's value the most (0.379, 0.884), so neither
   the lower σ nor the speed changes are the cause. The common part of all four runs is the MIG fine-tuning itself
   (768 envs, a fresh optimizer and 20 critic-only epochs from an A100 checkpoint, 2000 epochs) and the level grid
   0.25; v4.1's own MIG smoke test also lost robustness and recovered on the A100 (sec. 28).
3. Differences of about 0.02 in lost rate are within the play noise (600-770 blocks per play), so the ranking
   between the ablations is weak; the gap to v4.1 (0.06-0.10) is not.

**Control run** `64_v41_control`: the same job with every v4.2 change off (v4.1's σ, phase weight 1, no speed changes,
level grid 0.1): v4.1 itself fine-tuned for 2000 more epochs on the MIG slice. If it loses robustness like the four
runs above, the loss is the MIG fine-tuning, and the pilots can only be compared with each other (an A100 run
decides); if it keeps v4.1's numbers, the v4.2 changes together cost robustness.

## 32. Actuation-limit test: how well can any arm command stop? (job 13)

**Why.** Every training change so far moved the decelerating error at level 1 by a few hundredths at most (v4 → v4.2:
0.14 → 0.13 m/s). Either the policy has not learnt what the arm could do, or the arm cannot do much better: its joint
targets move at most ~0.52 rad/s (armMovingAverage 0.1 × dofSpeedScale 1.5 × armSpeedMult 3.45; 20-35% of the arm
actions sit at that limit while moving) and the joints follow their targets through PD drives, with a lag. The test
separates the two by replacing the policy's arm with a controller that cannot be wrong about the reference.

**The scripted arm** (`isaacgymenvs/tasks/simtoolreal/oracle_control.py`, task `SimToolRealTrajectoryTimedOracle` in
`oracle_env.py`, play only). While a block moves, the arm's 7 actions come from a controller that knows the reference:
commanded head twist = reference velocity (optionally taken a few steps ahead) + gain × position error, and reference
angular velocity + gain × orientation error; joint velocities from the arm's Jacobian (Isaac Gym's, link 7, moved to
the head point; damped least squares); then the same action pipeline as the policy's (actions clipped to [-1, 1]).
Two ways to turn joint velocities into actions:

- *rate*: the targets move at the commanded joint velocity (what the policy's action means);
- *lead T*: the targets are put T seconds ahead of the joints along the commanded velocity, so the drives pull the
  joints at that velocity; to stop, the targets are pulled back onto the joints as fast as the rate limit allows.

The hand keeps the policy's actions (it holds the tool), and outside the moving phase the policy drives the arm as
usual. The envs form 17 groups: group 0 is v4.1 itself (the matched baseline), groups 1-16 the controller with mode
rate / lead 0.05 / 0.10 / 0.20 s × feed-forward lead 0 / 5 steps × gain 5 / 15 1/s. Per group the same statistics as
the task's own (phases by the reference's acceleration, |dv| with the 3-step head velocity), plus how often the arm
actions sit at ±1 while decelerating.

**Reading it.** v4.1 at level 1 on v4.1's blocks has decelerating |dv| 0.139 m/s (accelerating / steady 0.072). If the
best scripted setting stops much better (e.g. ≤ 0.07) the limit is the policy, and training changes can still pay; if
it also stays near 0.12-0.14 with its actions at ±1 while decelerating, the arm's rate limit and drives set the floor,
and the levers are the control settings (armSpeedMult, the rate limit, drive gains) or the reference's a_max, not the
training. A scripted controller is a lower bound on what is possible only for this family of controllers, so a poor
result is strong evidence for the limit only together with saturated actions.

```bash
sbatch finetune_velocity/slurm/13_oracle_mig.sbatch      # tests, 55 min of play, the last [oracle] table
```
CPU tests: `python finetune_velocity/tests/test_oracle.py` (Jacobian at the head point, damped least squares,
orientation error, the two action modes, groups).

### 32.1 Result of job 13, and an offline review of what limits level 1

**Job 13 (24427164) answered nothing about the arm.** Group 0 (v4.1 itself) reproduced its numbers (lost 0.38 per
block, |dv| 0.074 / 0.071 / 0.135), but every scripted setting was far worse than the policy even when cruising (lost
0.75-0.83 per block, steady |dv| 0.14-0.44, decelerating 0.23-0.48), worse with higher gain and longer lead: a
feedback controller without a model of the drives oscillates. It also clipped each joint's action separately, which
turns the commanded direction whenever one joint hits its limit. A controller that cannot cruise says nothing about
what the arm can do when stopping. The reasons, and what does limit level 1, were then checked offline (no simulator,
`finetune_velocity/tools/`):

1. **The arm's dynamics** (`arm_inertia.py`: URDF, the env's default arm pose, the 0.33 kg hammer; drive gains from
   `utils.populate_dof_properties`). The shoulder joints carry 3.7-4.6 kg m² with kp 600, kd 27: natural frequency
   1.8-2.0 Hz, damping ratio 0.26-0.28 (the gains were set for ζ 0.3 *with* the motor armature, which the simulation
   leaves out). The arm is an underdamped ~2 Hz system: a target that simply stops makes it ring, which is what the
   scripted controller did.
2. **The actuation is not the limit** (`actuation_floor.py`). One joint drives the head; the best action sequence
   under the real limits (target rate 0.52 rad/s, actions in [-1, 1], the PD drive, 60 Hz), knowing the whole
   reference (the policy sees 0.5 s ahead), tracks v4.1's level-1 blocks with |dv| 0.009 / 0.000 / 0.006 m/s
   (shoulder joints; elbow 0.018 / 0.013 / 0.012), against v4.1's 0.072 / 0.072 / 0.139. A third of its actions are
   at the limit while decelerating: stopping needs the target pulled back early and hard, shaped to the arm's ringing,
   but it is possible. The model ignores coupling between joints, gravity changes and turning, so the real floor is
   higher, but not by a factor of 10-20. The braking test proposed after job 13 is therefore not needed.
3. **The level-1 velocity reward pays little for improving where the errors are** (`timing_bias.py`). The velocity
   reward is exp(-|dv| / (σv max(|v_ref|, 0.1))) with σv annealed to 0.15 at level 1 (Leo's success threshold, used
   as the kernel width), so the tolerance while decelerating is ~0.03 m/s. Improving the decelerating error from 0.14
   to 0.10 m/s raises it from 0.011 to 0.033 of the maximum per step (+0.021); with level 0's σv 0.5 the same
   improvement is worth +0.103; cruising 0.072 → 0.05 m/s: +0.061 against +0.121. The position kernel is less
   affected: at d 2.7 cm σpos 0.01 m still has a slope (6.7 per m against 11.6 with 0.05). Note: v4.2's phase weighting
   (5 ×) already multiplied the decelerating steps' gain by 5, more than a wide kernel would, and gained 0.01 m/s in
   a 2000-epoch MIG pilot; that pilot is ~60 A100 epochs of data (768 envs against 24576), too little to say whether
   either works at scale (sec. 25: 1-h pilots never showed learning).
4. **Half a control step of timing error in the velocity comparison.** The head velocity is (p_t - p_{t-3}) / 3 dt,
   centred 1.5 steps back, but it is compared with v_ref at `tau_v = clock - 0.5 (velWindow - 1)` = 1 step back. A
   perfect follower is charged a dt / 2: 0.015 m/s on average while accelerating or decelerating at level 1 (up to
   0.05 at 6 m/s²), which costs it 40% of the velocity reward there, and the reward favours leading the reference by
   half a step. Small next to 0.14, but wrong; the fix is `tau_v = clock - 0.5 velWindow`.

**What this means.** The weak stops at level 1 are not the arm: they are a learning problem. Two causes fit the
data: a weak learning signal (decelerating steps are 3% of the moving steps and, with the narrow kernels, pay little
for improving) and too little training on level-1 blocks (v4.1 reached L_max 1 late in its run). Raising the signal
(wide kernels, phase weighting) addresses the first; training longer at L_max 1 the second. Only A100 runs can tell
them apart, with a control run that trains equally long without the reward changes (sec. 33).

## 33. v4.3: a stronger learning signal at level 1, against a control run (smoke job 14, then two A100 runs)

**Design** (`trajectory_v43.yaml`, from v4.1 epoch 2250, everything else as v4.1):
1. **Wide + narrow tracking kernels** (`timed.wideShare` 0.5, `sigmaPosWide` 0.05 m, `sigmaVWide` 0.5):
   q = 0.5 exp(-err / σ_level) + 0.5 exp(-err / σ_wide) for the position and the velocity term. The narrow half keeps
   paying for precision as before (σ falls to the success thresholds at level 1); the wide half (level 0's widths, where
   the policy learnt well) keeps paying for improvement where the narrow one pays little: decelerating 0.14 → 0.10 m/s
   is worth +0.062 per step instead of +0.021 (× 3), cruising × 1.5 (32.1). `trajectory_goals.tracking_kernel`.
2. **Phase weighting 5 ×** as in v4.2 (accelerating / decelerating steps and 0.15 s after them; the only change with a
   gain in the MIG pilots). With both, a decelerating step's gain for that improvement is ~15 × v4.1's.
3. **The velocity-window timing fix** (32.1, `trajectory_goals.velocity_window_centre`): the head velocity is compared
   with v_ref at the window's true centre, k_eff / 2 steps back. It is the default in `trajectory.yaml` now
   (`timed.legacyVelCentre: false`), so it applies to the control run and to every later evaluation, v4.1's included;
   `legacyVelCentre: true` reproduces the old comparison.
4. Not taken from v4.2: the speed changes inside blocks, the arm σ, the level grid (no effect, or a cost, in 31.2).
   L_max starts at 1 (`curriculum.initLevel`), where v4.1 ended.

**Control run** (`trajectory_v43_control.yaml`): v4.1 continued from the same checkpoint for as long, with the same
start level and the timing fix, nothing else changed. v4.3 against the control separates the reward changes from the
effect of more training at L_max 1 (the other explanation in 32.1).

**Smoke test** (`slurm/14_smoke_v43_mig.sbatch`, MIG, ~40 min): the CPU tests (20: `test_velocity_window_centre`,
`test_tracking_kernel` new), then 200 epochs from v4.1 with `trajectory_v43.yaml`, then checks: the settings the
task printed (wide kernel share 0.5, phase weight 5, velocity window centre exact), errors, the first and last
`[trajectory]` lines (they end with the narrow kernels' mean, `narrow q_pos ... q_v ...`; `q_pos` / `q_v` earlier in
the line are the mixed kernels), NaN in the tracking reward, the checkpoints at epochs 100 and 200. It checks that the
code runs, not learning.

**A100 runs** (after the smoke test passes; both at once, 8 h each):
```bash
CK=runs/52_v41_a100/nn/last_52_v41_a100_ep_2250_rew_15055.737.pth
sbatch --export=ALL,NAME=66_v43_a100,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v43.yaml,EXTRA=train.params.config.bounds_loss_coef=0.01 finetune_velocity/slurm/6_train_traj_a100.sbatch
sbatch --export=ALL,NAME=67_v43_control,CKPT=$CK,NODR=1,TRAJCFG=finetune_velocity/trajectory_v43_control.yaml,EXTRA=train.params.config.bounds_loss_coef=0.01 finetune_velocity/slurm/6_train_traj_a100.sbatch
```
**How they are judged** (deterministic play at level 1 on v4.1's blocks, all three policies with the timing fix,
compared at the same epoch): v4.3's decelerating |dv| at least 0.02 m/s below the control's, with the lost rate not
more than 0.03 above it → the learning signal was the limit; both improve alike → it was training time at L_max 1;
neither improves → the limit is elsewhere, and training changes stop here. Then DexToolBench and the strike
evaluation for the better one.

### 33.1 Final evaluation of v4.3, and the scratch file-count quota

v4.3 (`66_v43_a100`, epoch 2250) is the project's final model. Both A100 runs ran their 8 h (epochs 250 / 1000 / 2250
saved as periodic checkpoints by both; rl_games saves those only when the reward is not a new best). Training
statistics (sampled actions, all levels; v4.3 against the control, last sixth of the run): lost 0.207 vs 0.244, hard
blocks lost 0.333 vs 0.394, d 2.31 vs 2.42 cm, decelerating |dv| 0.127 vs 0.134, hard decelerating 0.147 vs 0.154,
accelerating / steady equal (0.095 / 0.094 vs 0.096 / 0.096). Deterministic play: job `15` logic, results below when in.

**Scratch quota (6 Dec).** The course group `zt-cmsc848x` exceeded its BeeGFS file-count (chunk) limit: 675,285
used against 450,000 (`beegfs-ctl --getquota --gid <gid> --mount=/scratch/zt1`), while its space was below the limit
(85 of 93 GiB); `scratch_quota` shows only space. No new file can be created in the group's scratch (git pull fails),
and this project's own folder holds only ~40k files, so the fix is the group's (course staff / HPC). Meanwhile jobs
run from a clone in home (personal quota) with `SIMTOOLREAL_DIR` (`slurm/_common.sh`), the scratch `.venv`,
`pretrained_policy` and the needed `runs/<name>` linked in, outputs written in the clone.

**Remaining evaluations of the final model**, all with existing harnesses: deterministic play at levels 0 and 1
against the control and v4.1 (running); the strike evaluation (29.3-29.6) against the released model, v4 and v4.1;
DexToolBench (30). Not done: Leo's sweep / slice / slice_tomato / flick (29: phase 1 was plate (the force gauge) and
nail; sweep deferred, the others not planned).

## 34. Strike video, rendered offline from recorded simulation states

The compute nodes have no graphics (cameras are off), so the video is made in two steps:
1. **Recording** (`slurm/16_record_strike_mig.sbatch`, MIG, ~25 min): `run_strike_eval.py --record <file>.npz` stores
   the pose of every rigid body of the first envs (robot links, hand, hammer, goal hammer, table, gauge) at every
   control step (60 Hz), with the actors' body names and the per-env strike metrics. Runs: the released model (pose
   goals, last goal 2 cm past the surface, v\* 0.4 m/s) and the final model v4.1 (v\* 0.2 and 0.4 m/s; job 24434631,
   `RUN=52_v41_a100,EPOCH=2250,LABEL=v41`), the mallet on the gauge; all 8 recorded envs struck in each run.
2. **Rendering** (`force_eval/render_strike_video.py`; numpy, matplotlib, ffmpeg; no Isaac Gym): each body's visual
   meshes from its URDF (links merged by `collapse_fixed_joints` attached to the body they were merged into;
   full resolution by default, `--detail 1` decimates by vertex clustering for quick previews) are placed at the recorded poses and drawn with flat shading, side by side per
   recording, aligned at each one's first contact: real time from 1.5 s before to 0.6 s after, then the 0.4 s around
   contact at 1/4 speed. Nothing is simulated, interpolated or smoothed: every frame is one recorded control step. The
   shown env is chosen by a fixed rule, the median contact speed error among the recorded envs that struck, and the
   caption says so; the translucent hammer is the policy's current goal pose, the dashed line the reference head path.
   **Goal hammer of timed runs.** The `goal_object` actor is written to the simulator only when a goal is (re)set, so
   during a timed block it stays at the block's start pose while the policy is given a reference that moves every
   control step (`goal_states` / `_ref`). The first video drew that stale actor, so the goal looked like it trailed
   the hammer by several cm. The renderer now draws, for timed runs, the actor's pose at the start of the MOVE phase
   shifted along the recorded reference head path (`ref_head`; orientation is fixed during the stroke). With it the
   hammer of v4.1 follows its goal within ~1 cm and with no time lag (best time shift 0-1 control steps, both speeds).
   For the released policy the actor is the waypoint goal it actually sees and is drawn as recorded; it reaches each
   waypoint about 12 control steps (0.2 s) after the waypoint is set.
   CPU test: `tests/test_render_strike.py` (synthetic recording from the robot's forward kinematics).

**Whole episode** (`--episode --speed 0.5 --half 0.30 --lift 0.12 --size 7`): the recordings start at the reset,
so they also hold the grasp. With `--episode` the video plays from the hammer at rest on the table (after the spawn
drop) to 0.6 s after contact at the given speed, then the same slow motion around contact, with a wider view and a
label naming the stage (grasp / lift and carry to the start pose / strike / contact; from the recorded hammer height,
the MOVE phase start and the contact step). v4.1, v\* 0.4 m/s, env 7: lifted at 0.57 s, strike starts at 2.32 s,
contact at 2.57 s (`v41_full_episode.mp4`). `--wide` frames the whole scene instead (robot from its base, table,
hammer, gauge; `--half 0.55 --lift 0.15 --zoom 1.45 --elev 12`, `v41_full_episode_wide.mp4`). No floor is drawn: the
table is a 0.475 x 0.4 x 0.3 m box that the simulation holds 0.23-0.53 m above the robot's base plane.
The recorded arm motion is smooth (no velocity reversals of links 4 and 7 up to contact; deviation from a 15-step
moving average 3-6 mm rms); v4.1 moves its wrist about twice as fast as the released policy (mean 0.22 vs 0.10 m/s).

`--slow 0` leaves out the slow-motion replay (for real-time clips, e.g. `--episode --speed 1 --slow 0`).

Caption for slides / report: "Rendered offline from recorded Isaac Gym simulation states (60 Hz)."

### 33.2 Final evaluation: v4.1 stays the final model

Deterministic play (exact velocity-window centre for all three, epoch 2250 of both new runs):

| | v4.3 | control (v4.1 continued at full difficulty) | v4.1 |
|---|---|---|---|
| level 0: track / lost / static, decelerating \|dv\| | 0.807 / 0.022 / 0.972, 0.053 | 0.804 / 0.013 / 0.968, 0.052 | 0.806 / 0.018 / 0.968, 0.052 |
| level 1: track / lost / static | 0.109 / 0.398 / 0.906 | 0.110 / 0.396 / 0.942 | 0.123 / 0.386 / 0.933 |
| level 1: failed blocks, decelerating \|dv\| | 15.3%, 0.135 | 8.8%, **0.117** | 10.4%, 0.147 |

Strike evaluation (per policy, mallet on the gauge: slope of v_c on v\*, median speed error, speed-accurate strikes):
v4.1 0.95 / 0.10 / 0.69; `v41_check` (v4.1 again with the current code, jobs 24432659-60) 0.95 / 0.10 / 0.69,
identical, so the code is not the cause; **v4.3 -0.09 / 0.60 / 0.00; control -0.03 / 0.83 / 0.00**: both strike at
~0.12-0.14 m/s whatever v\* is, like the released model.

1. The reward changes of v4.3 did not beat the control at level 1 (the criterion of sec. 33 failed).
2. Continuing v4.1's training at full difficulty for 8 h improved tracking at level 1 (decelerating |dv| 0.147 ->
   0.117, failed blocks 10.4% -> 8.8%) but **both continued runs lost the speed-controlled strike**. Common to the
   two: 8 h more of training from v4.1 epoch 2250 with L_max 1 from the start, and the velocity-window timing fix in
   the reward. Which of these causes it was not tested; the strike is not among the training blocks (a set pose, then
   a straight stroke into a surface), so more training on the trajectory blocks can move the policy away from it.
3. **v4.1 (52_v41_a100 epoch 2250) remains the final model**: the only one with speed-controlled strikes and complete
   evaluations (sec. 28-30). DexToolBench of v4.3 timed out unfinished and was not repeated.
