"""Velocity error of a PERFECT follower as the timed task measures it: head velocity (p_t - p_{t-3}) / (3 dt), compared
with v_ref at tau_v = (clock - 1) dt (the code's 'window centre') vs the true centre (clock - 1.5) dt. And the
velocity-reward kernel exp(-|dv| / (sigmaV max(|v_ref|, 0.1))) at level 1 (sigmaV 0.15) for these errors.devlog section 32.1.

    python finetune_velocity/tools/timing_bias.py          (from the repo root)
"""
import sys
import numpy as np
sys.path.insert(0, "finetune_velocity/tests")
import test_trajectories as T  # noqa: E402
sys.path.insert(0, "finetune_velocity/tools")
from actuation_floor import blocks, DT  # noqa: E402

for level, sig in ((0.0, 0.5), (1.0, 0.15)):
    bl = blocks(level)
    out = {k: {"code": [], "true": [], "vref": []} for k in ("acc", "std", "dec")}
    for v in bl:
        fine = 20
        tf = np.arange(0, len(v) * fine) * DT / fine
        vf = np.interp(tf, np.arange(len(v)) * DT, v)
        s = np.concatenate([[0], np.cumsum(vf[:-1]) * DT / fine])
        S = s[::fine]
        def vr(t):
            return np.interp(t, np.arange(len(v)) * DT, v)
        for k in range(3, len(v) - 1):
            if v[k] <= 1e-4 and v[k - 1] <= 1e-4:
                continue
            a = (vr((k + 1) * DT) - vr((k - 1) * DT)) / (2 * DT)
            ph = "acc" if a > 1 else ("dec" if a < -1 else "std")
            vh = (S[k] - S[k - 3]) / (3 * DT)
            out[ph]["code"].append(abs(vh - vr((k - 1) * DT)))
            out[ph]["true"].append(abs(vh - vr((k - 1.5) * DT)))
            out[ph]["vref"].append(vr((k - 1) * DT))
    print(f"== level {level:.0f} (sigmaV {sig}): perfect follower, mean |dv| (code's centre / true centre); "
          f"velocity reward exp(-|dv|/(sigmaV max(v,0.1))) for the perfect follower and for |dv| = 0.07 / 0.14")
    for ph, d in out.items():
        c, t_, vref = map(np.array, (d["code"], d["true"], d["vref"]))
        tol = sig * np.maximum(vref, 0.1)
        print(f"  {ph}: steps {len(c):6d}, |dv| {c.mean():.4f} / {t_.mean():.4f} m/s (max {c.max():.3f}); "
              f"reward perfect {np.exp(-c / tol).mean():.2f}, |dv| 0.07 {np.exp(-0.07 / tol).mean():.3f}, "
              f"0.14 {np.exp(-0.14 / tol).mean():.4f}, 0.10 {np.exp(-0.10 / tol).mean():.4f}; mean tolerance {tol.mean():.3f}")
