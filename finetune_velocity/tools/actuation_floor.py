"""Lower bound on velocity tracking set by the arm's actuation (offline, no simulator).

One arm joint drives the head (lever L): I qdd = kp (u - q) - kd qd (PhysX PD drive, target velocity 0), the target u
moves by r * dt * a per control step (a in [-1, 1], r = 0.52 rad/s: armMovingAverage 0.1 x dofSpeedScale 1.5 x
armSpeedMult 3.45), control at 60 Hz, u held over the step. For each reference block (the real sampler, v4.1 settings
at a level) the action sequence that best tracks the reference velocity (least squares over the whole block, the
controller knows the whole future) is found under these limits; its errors are then measured as the task measures
them: phases by the reference acceleration (|a_ref| > 1 m/s^2), |dv| = |3-step average of the head speed - v_ref at
the window centre|. Speed only (a straight path through one joint); real motion spreads over joints and turns.
devlog section 32.1.

    python finetune_velocity/tools/actuation_floor.py      (from the repo root; ~3 min on a CPU)
"""
import sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import lsq_linear

sys.path.insert(0, "finetune_velocity/tests")
import test_trajectories as T  # noqa: E402
tg = T.tg

DT, R = 1 / 60, 0.1 * 1.5 * 3.45
JOINTS = {  # I_eff (URDF, default pose, + 0.33 kg tool), head lever, kp, kd (utils.populate_dof_properties)
    "J1 shoulder yaw": (3.75, 0.757, 600, 27.03), "J2 shoulder pitch": (4.64, 0.840, 600, 27.03),
    "J4 elbow": (1.18, 0.496, 400, 22.07), "J3": (0.97, 0.364, 500, 24.67),
}


def blocks(level, n=400, seed=3):
    g, pos, q, off, axis, sym = T._inputs(n=n, seed=seed)
    P = T._v42_params(level, change_prob=0.0)  # v4.1's sampler
    out = tg.sample_motion_chunks(pos, q, off, axis, sym, T.VMIN, T.VMAX, P, generator=g)
    f = np.asarray(out["feasible"])
    sp, t, S, nw = T._schedule(out, out["feasible"])
    sp, t, nw = np.asarray(sp), np.asarray(t), np.asarray(nw)
    res = []
    for i in range(len(nw)):
        ti = np.concatenate([[0.0], t[i, :nw[i]]]); vi = np.concatenate([[0.0], sp[i, :nw[i]]])
        grid = np.arange(0.0, ti[-1] + 0.3, DT)
        res.append(np.interp(grid, ti, vi, right=0.0))
    return res


def model(I, kp, kd):
    A = np.array([[0, 1], [-kp / I, -kd / I]]); B = np.array([0, kp / I])
    M = expm(np.block([[A, B[:, None]], [np.zeros((1, 3))]]) * DT)
    return M[:2, :2], M[:2, 2]


def floor(v_head, I, L, kp, kd):
    Ad, Bd = model(I, kp, kd)
    n = len(v_head)
    # qdot_k (after step k) = sum_j H[k, j] u_j, u_j = R DT sum_{m <= j} a_m  (start at rest, u = q = 0)
    H = np.zeros((n, n)); x = np.zeros(2)
    imp = []
    xs = Bd.copy()
    for d in range(n):
        imp.append(xs[1]); xs = Ad @ xs
    for k in range(n):
        H[k, :k + 1] = np.array(imp[:k + 1])[::-1]
    G = H @ (np.tril(np.ones((n, n))) * R * DT)
    w_ref = v_head / L
    sol = lsq_linear(G, w_ref, bounds=(-1, 1), method="bvls", max_iter=2000)
    qd = G @ sol.x
    return qd * L, sol.x


def metrics(v_ref, v):
    a_ref = np.gradient(v_ref, DT)
    v3 = np.convolve(v, np.ones(3) / 3, mode="same")
    vr3 = v_ref  # reference at the window centre
    mv = v_ref > 1e-4
    dv = np.abs(v3 - vr3)
    ph = {"acc": mv & (a_ref > 1), "std": mv & (np.abs(a_ref) <= 1), "dec": mv & (a_ref < -1)}
    return {k: (dv[m].sum(), m.sum()) for k, m in ph.items()}


if __name__ == "__main__":
    for level in (0.0, 1.0):
        bl = blocks(level)
        print(f"== level {level:.0f}: {len(bl)} blocks, peak head speed mean {np.mean([b.max() for b in bl]):.3f} m/s")
        for name, (I, L, kp, kd) in JOINTS.items():
            acc = {"acc": [0, 0], "std": [0, 0], "dec": [0, 0]}; sat = []; infeas = 0
            for v in bl:
                if v.max() / L > R:
                    infeas += 1
                vh, a = floor(v, I, L, kp, kd)
                for k, (s, c) in metrics(v, vh).items():
                    acc[k][0] += s; acc[k][1] += c
                dec = np.gradient(v, DT) < -1
                if dec.any():
                    sat.append(np.mean(np.abs(a[dec]) > 0.99))
            r = {k: s / max(c, 1) for k, (s, c) in acc.items()}
            zeta = kd / (2 * np.sqrt(kp * I))
            print(f"  {name:18s} I {I:.2f} L {L:.3f} (f_n {np.sqrt(kp / I) / 2 / np.pi:.2f} Hz, zeta {zeta:.2f}): "
                  f"best |dv| acc / std / dec {r['acc']:.3f} / {r['std']:.3f} / {r['dec']:.3f} m/s; "
                  f"actions at the limit while decelerating {np.mean(sat) if sat else float('nan'):.2f}; "
                  f"blocks above the joint's speed limit {infeas / len(bl):.2f}")
