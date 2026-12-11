# Archive: experiments after the final model

These configs and job scripts belong to experiments made **after V5** (the final model of the report, called v4.1 in
the development log). They are kept for the record and are not needed to check or reproduce the report.

| File | What it was | Development log |
|---|---|---|
| `trajectory_v42.yaml`, `12_pilot_v42_mig.sbatch` | v4.2: extra weight on speed-up / slow-down steps, speed changes inside blocks, lower arm exploration (MIG pilot and ablations) | section 31 |
| `trajectory_v43.yaml`, `trajectory_v43_control.yaml`, `14_smoke_v43_mig.sbatch`, `15_eval_v43_mig.sbatch` | v4.3 (wide + narrow tracking kernels) and its control run (V5 trained further), smoke test and evaluation | section 33 |
| `actuation_limit_test/` | the actuation-limit test: the timed task with the arm driven by a scripted controller that knows the reference (`oracle_env.py`, `oracle_control.py`, job script, CPU test), offline analyses of how well the arm could stop (`actuation_floor.py`, `arm_inertia.py`, `timing_bias.py`), and `compare_training.py`, used to compare the v4.3 runs | sections 32, 33 |

The YAML files are merged over `finetune_velocity/trajectory.yaml` (V5's settings) by
`launch_from_pretrained.py --trajectory-config`. The v4.3 files turn on the velocity-window timing fix
(`timed.legacyVelCentre: false`) themselves, as those runs were trained with it. The files in
`actuation_limit_test/` are kept as they were and do not run from here: to rerun the test, move `oracle_env.py` and
`oracle_control.py` back to `isaacgymenvs/tasks/simtoolreal/` and register `SimToolRealTrajectoryTimedOracle` in
`isaacgymenvs/tasks/__init__.py` again. Section numbers refer to
[`../docs/devlog.md`](../docs/devlog.md).
