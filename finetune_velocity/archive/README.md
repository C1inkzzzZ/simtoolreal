# Archive: experiments after the final model

These configs and job scripts belong to experiments made **after V5** (the final model of the report, called v4.1 in
the development log). They are kept for the record and are not needed to check or reproduce the report.

| File | What it was | Development log |
|---|---|---|
| `trajectory_v42.yaml`, `12_pilot_v42_mig.sbatch` | v4.2: extra weight on speed-up / slow-down steps, speed changes inside blocks, lower arm exploration (MIG pilot and ablations) | section 31 |
| `trajectory_v43.yaml`, `trajectory_v43_control.yaml`, `14_smoke_v43_mig.sbatch`, `15_eval_v43_mig.sbatch` | v4.3 (wide + narrow tracking kernels) and its control run (V5 trained further), smoke test and evaluation | section 33 |

The YAML files are merged over `finetune_velocity/trajectory.yaml` (V5's settings) by
`launch_from_pretrained.py --trajectory-config`. The v4.3 files turn on the velocity-window timing fix
(`timed.legacyVelCentre: false`) themselves, as those runs were trained with it. Section numbers refer to
[`../docs/devlog.md`](../docs/devlog.md).
