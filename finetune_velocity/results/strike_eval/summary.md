# Strike evaluation summary (21 runs from finetune_velocity/results/strike_eval)

## Force gauge

| policy | hammer | v* | envs | top | strike | dropped | drop after contact (s) | v_c | \|v_c−v*\|/v* | kept | m·v_c (N·s) | push (N) | J100 (N·s) | speed-accurate strikes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| released | claw_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.046 | 0.77 | 0.32 | 0.0022 | 0.2 | 0.014 | 0.00 |
| released | claw_hammer | 0.3 | 32 | 1.00 | 0.97 | 0.00 | nan | 0.043 | 0.86 | 0.28 | 0.0021 | 0.5 | 0.027 | 0.00 |
| released | claw_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.03 | 18.27 | 0.029 | 0.93 | 0.24 | 0.0014 | 0.0 | 0.000 | 0.00 |
| v4 | claw_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.72 | 2.22 | 0.194 | 0.05 | 0.78 | 0.0093 | 6.9 | 0.307 | 0.94 |
| v4 | claw_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.97 | 2.18 | 0.303 | 0.05 | 0.94 | 0.0145 | 7.4 | 0.302 | 1.00 |
| v4 | claw_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.81 | 2.11 | 0.340 | 0.15 | 0.96 | 0.0162 | 7.4 | 0.358 | 0.50 |
| v41 | claw_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.152 | 0.24 | 0.54 | 0.0073 | 3.9 | 0.327 | 0.06 |
| v41 | claw_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.246 | 0.18 | 0.71 | 0.0118 | 3.8 | 0.387 | 0.19 |
| v41 | claw_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.311 | 0.22 | 0.78 | 0.0149 | 3.7 | 0.423 | 0.00 |
| released | mallet_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.140 | 0.32 | 0.72 | 0.0465 | 3.7 | 0.313 | 0.12 |
| released | mallet_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.03 | 10.75 | 0.089 | 0.70 | 0.50 | 0.0295 | 2.9 | 0.231 | 0.00 |
| released | mallet_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.128 | 0.68 | 0.74 | 0.0425 | 3.0 | 0.256 | 0.00 |
| released (+2 cm) | mallet_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.41 | 9.18 | 0.110 | 0.45 | 0.60 | 0.0365 | 5.0 | 0.390 | 0.00 |
| released (+2 cm) | mallet_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.53 | 11.10 | 0.161 | 0.46 | 0.87 | 0.0535 | 5.9 | 0.483 | 0.06 |
| released (+2 cm) | mallet_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.44 | 10.98 | 0.191 | 0.52 | 0.93 | 0.0636 | 6.6 | 0.593 | 0.00 |
| v4 | mallet_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.09 | 9.78 | 0.217 | 0.10 | 0.71 | 0.0722 | 7.9 | 0.635 | 0.78 |
| v4 | mallet_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.282 | 0.06 | 0.82 | 0.0939 | 7.6 | 0.733 | 0.78 |
| v4 | mallet_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.292 | 0.27 | 0.77 | 0.0973 | 8.4 | 0.666 | 0.12 |
| v41 | mallet_hammer | 0.2 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.227 | 0.14 | 0.73 | 0.0758 | 5.4 | 0.335 | 0.59 |
| v41 | mallet_hammer | 0.3 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.321 | 0.08 | 0.76 | 0.1068 | 6.0 | 0.448 | 0.84 |
| v41 | mallet_hammer | 0.4 | 32 | 1.00 | 1.00 | 0.00 | nan | 0.436 | 0.11 | 0.88 | 0.1453 | 4.8 | 0.494 | 0.62 |

## Per policy

slope of v_c on v*: 1 = the contact speed follows the command, 0 = ignores it. kept: share of the approach's peak speed still there at contact (1 = no slowing down before contact). Momentum slope: how much the hammer's momentum at contact grows per m/s of commanded speed.

| policy | hammer | fixture | slope of v_c on v* | median \|v_c−v*\|/v* | median kept | momentum slope (N·s per m/s) | median push (N) | dropped | speed-accurate strikes (all envs) |
|---|---|---|---|---|---|---|---|---|---|
| released | claw_hammer | gauge | -0.09 | 0.87 | 0.28 | -0.004 | 0.2 | 0.01 | 0.00 |
| released | mallet_hammer | gauge | -0.12 | 0.65 | 0.64 | -0.041 | 3.0 | 0.01 | 0.04 |
| released (+2 cm) | mallet_hammer | gauge | 0.46 | 0.47 | 0.84 | 0.152 | 5.9 | 0.46 | 0.02 |
| v4 | claw_hammer | gauge | 0.74 | 0.06 | 0.91 | 0.036 | 7.4 | 0.83 | 0.81 |
| v4 | mallet_hammer | gauge | 0.36 | 0.13 | 0.75 | 0.119 | 7.9 | 0.03 | 0.56 |
| v41 | claw_hammer | gauge | 0.79 | 0.21 | 0.70 | 0.038 | 3.8 | 0.00 | 0.08 |
| v41 | mallet_hammer | gauge | 0.95 | 0.10 | 0.77 | 0.315 | 5.4 | 0.00 | 0.69 |

