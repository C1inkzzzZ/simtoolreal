"""The numpy parts of the strike evaluation (run_strike_eval.py), testable without Isaac Gym
(finetune_velocity/tests/test_strike.py): the goals, the timed reference, and the per-env metrics from the recorded
states. devlog section 29."""
import re

import numpy as np

import strike as st

DT = 1.0 / 60.0
WINDOWS = {"J50": 3, "J100": 6, "J300": 18}  # control steps after contact over which the gauge impulse is summed
TOUCH = 2e-4  # m of fixture travel that counts as contact (0.18 N on the gauge at K 900 N/m)
MOVE, END = 2, 3  # trajectory_env phases
TABLE_TOP = 0.38 + 0.15
APPROACH = 0.05  # m above the surface: the approach window for the speed kept at contact
GEOM_TOL = 0.002  # m: a hammer point this close above the fixture's top counts as contact
PUSH_FROM, PUSH_TO = 6, 12  # steps after contact over which the push is measured (100-200 ms)


def timed_reference(tr: dict) -> dict:
    """The swing of a strike trace as a timed-task block: the start (top pose, at rest) and one waypoint per control
    step after it until the reference comes to rest below the surface."""
    first = int(np.argmax(tr["phase"] != "hold"))
    last = int(np.where((tr["phase"] == "swing") | (tr["phase"] == "through"))[0][-1])
    idx = np.arange(first + 1, last + 1)
    head = tr["head"][idx]
    s = np.cumsum(np.linalg.norm(np.diff(np.concatenate([tr["head"][first:first + 1], head]), axis=0), axis=1))
    vel = tr["head_vel"][idx].copy()
    vel[-1] = 0.0  # the end stop is at rest
    tan = np.where(np.linalg.norm(vel, axis=1, keepdims=True) > 1e-6, vel, np.array([0.0, 0.0, -1.0]))
    tan = tan / np.linalg.norm(tan, axis=1, keepdims=True)
    return {"start_pos": tr["obj_pos"][first].tolist(), "start_quat": tr["obj_quat"][first].tolist(),
            "wp_pos": tr["obj_pos"][idx].tolist(), "wp_quat": tr["obj_quat"][idx].tolist(), "wp_vel": vel.tolist(),
            "wp_tan": tan.tolist(), "wp_head": head.tolist(), "wp_s": s.tolist(),
            "wp_time": ((idx - first) * tr["dt"]).tolist(), "contact_time": float(tr["hit_idx"] - first) * tr["dt"]}


def build_goals(kind: str, hammer: str, tr: dict, demo: dict, goals_mode: str = "strike", beyond: float = 0.0,
                rise: float = 0.10):
    """Fixed goal states and the index of the strike's top pose among them (None for DexToolBench's own goals):
    the lift pose (DexToolBench swing_down's first goal), approach goals up to the top pose, and for pose policies
    the strike's pose goals after it (timed policies get the strike as the block that starts at the top pose)."""
    if goals_mode == "dtb":
        return np.asarray(demo["goals"], float), None
    lift = np.asarray(demo["goals"][0], float)
    top = np.r_[tr["obj_pos"][0], tr["obj_quat"][0]]
    approach = st.approach_goals(hammer, lift, top, rise=rise)  # ... up to and including the top pose
    idx_top = len(approach)
    if kind == "pose":
        strike = st.pose_goals(tr, beyond=beyond)
        assert np.allclose(strike[0], top)
        return np.concatenate([lift[None], approach, strike[1:]]), idx_top
    return np.concatenate([lift[None], approach]), idx_top


def first_episode_end(reset: np.ndarray) -> int:
    """Number of recorded steps in the first episode: up to and including the first step after which the env asked
    for an episode reset (reset_buf, executed at the start of the next step). progress_buf is no guide: the env zeroes
    it at every reached goal and, in the timed task, at every waypoint the reference passes (per-goal timers)."""
    k = np.where(reset)[0]
    return int(k[0]) + 1 if len(k) else len(reset)


def env_metrics(*, kind: str, fixture: str, hammer: str, P, idx_top, n_goals: int, K: float, C: float,
                x: np.ndarray, obj: np.ndarray, succ: np.ndarray, phase: np.ndarray, reset: np.ndarray,
                kpd: np.ndarray, palm: np.ndarray, top_pos) -> dict:
    """Metrics of one env from its recorded per-step arrays (each step's state after env.step):
    x (T,) fixture joint position (m, negative = pushed down), obj (T, 13) object root state, succ (T,) success count,
    phase (T,) trajectory phase (timed task), reset (T,) bool reset_buf, kpd (T,) keypoint distance to the current
    goal, palm (T, 3)."""
    hm = st.HAMMERS[hammer]
    P = np.asarray(P, float)
    T = len(x)
    r = {}
    t_end = first_episode_end(reset)
    r["episode_steps"], r["episode_reset"] = t_end, bool(t_end < T)
    R = np.stack([st.matrix_from_quat(q) for q in obj[:, 3:7]])
    rf = R @ np.asarray(hm.face, float)
    face = obj[:, :3] + rf
    r["goals_reached"] = int(min(succ[t_end - 1], n_goals))
    r["lifted"] = bool((succ[:t_end] >= 1).any())
    g0 = succ[:t_end] == 0
    r["min_kp_dist_lift"] = float(kpd[:t_end][g0].min()) if g0.any() else None
    r["max_obj_z"] = float(obj[:t_end, 2].max())
    if idx_top is None:  # DexToolBench goals (check runs): no strike
        return r
    started = ((phase[:t_end] == MOVE) | (phase[:t_end] == END)) if kind == "timed" else (succ[:t_end] >= idx_top + 1)
    s_idx = np.where(started)[0]
    r["started"] = bool(len(s_idx))
    if len(s_idx):
        r["start_step"] = int(s_idx[0])
    r["min_dist_to_top"] = float(np.linalg.norm(obj[:t_end, :3] - np.asarray(top_pos), axis=1).min())
    horiz = np.linalg.norm(face[:, :2] - P[:2], axis=1)
    # contact: any point of the hammer's collision meshes over the fixture's struck part and within GEOM_TOL of its top
    # (which moves with the fixture), or the fixture moved. Not the fixture's motion alone: a light touch (the 48-g claw
    # hammer, or a placed hammer) moves the gauge less than TOUCH, and the 20-N nail not at all, so that contact was
    # seen only once the arm pressed hard enough, too late to measure the speed it arrived with (devlog section 29.5)
    touch = x < -TOUCH
    lo, hi = st.fixture_box(fixture, P)
    pts = _points(hammer)
    face_pts, r_face = _face(hammer)
    for k in range(t_end):
        if touch[k]:
            continue
        top_k = P[2] + x[k] + GEOM_TOL
        W = obj[k, :3] + pts @ R[k].T  # any vertex over the struck part (edges, rims, the plate)
        over = (W[:, 0] >= lo[0]) & (W[:, 0] <= hi[0]) & (W[:, 1] >= lo[1]) & (W[:, 1] <= hi[1])
        if (over & (W[:, 2] <= top_k)).any():
            touch[k] = True
            continue
        # the flat face over a part smaller than it (the nail head): the mesh has vertices only on the face's rim
        F = obj[k, :3] + face_pts @ R[k].T
        d = np.linalg.norm(np.maximum(np.maximum(lo[:2] - face[k, :2], face[k, :2] - hi[:2]), 0.0))
        touch[k] = bool(F[:, 2].min() <= top_k and d <= r_face)
    touch[t_end:] = False
    first_touch = np.where(touch)[0]
    r["early_contact"] = bool(len(first_touch) and (not len(s_idx) or first_touch[0] < s_idx[0]))
    if len(first_touch):  # where things were at the first contact of all (diagnostics)
        k = int(first_touch[0])
        r["first_touch"] = {"step": k, "obj": obj[k, :3].tolist(), "face": face[k].tolist(), "palm": palm[k].tolist(),
                            "x_mm": float(1000 * x[k])}
    low = np.where(obj[:t_end, 2] < TABLE_TOP + 0.03)[0]  # the hammer's origin near the table: dropped or tipped
    low = low[low >= s_idx[0]] if len(s_idx) else low[:0]
    r["dropped"] = bool(len(low))
    if len(low):
        r["drop_step"] = int(low[0])
    # the strike: the first contact that begins at or after the start (a contact going on since before does not count)
    onset = touch & ~np.r_[False, touch[:-1]]
    c_idx = [int(k) for k in np.where(onset)[0] if len(s_idx) and k >= s_idx[0]]
    r["contact"] = bool(len(c_idx))
    if not c_idx:
        return r
    c = c_idx[0]
    fz = face[:, 2] - P[2]  # face height above the surface
    r["contact_step"] = c
    r["time_to_contact"] = (c - s_idx[0]) * DT
    r["face_offset_xy"] = float(horiz[c])
    r["face_height_at_contact"] = float(fz[c])
    if len(low):
        r["drop_after_contact_s"] = float((low[0] - c) * DT)
    # --- the strike itself, from the hammer's motion (independent of the fixture and of any push after contact) ---
    # downward face speed per step by finite differences of the face height (the root velocity in the state may refer
    # to the center of mass, not the frame origin); u[k] is the speed over step k-1 -> k
    u = np.full(len(fz), np.nan)
    u[1:] = (fz[:-1] - fz[1:]) / DT
    r["contact_speed"] = float(u[c - 1]) if c >= 2 else None  # over the step before the contact step
    vface = obj[c - 1, 7:10] + np.cross(obj[c - 1, 10:13], rf[c - 1])
    r["contact_speed_state"] = float(-vface[2])
    near = [k for k in range(max(1, c - 60), c) if fz[k] <= APPROACH]  # the last 5 cm before contact
    if near and r["contact_speed"] is not None:
        peak = float(np.nanmax(u[near]))
        r["approach_peak_speed"] = peak
        # share of the approach's peak speed still there at contact: ~1 for a strike, small when the hammer is
        # slowed down and placed on the surface
        r["speed_kept"] = float(r["contact_speed"] / peak) if peak > 1e-3 else None
    r["momentum"] = float(hammer_mass(hammer) * r["contact_speed"]) if r["contact_speed"] is not None else None
    r["contact_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-(R[c] @ np.asarray(hm.face_normal))[2], -1, 1))))
    # what was recorded around the contact, so that any measure can be recomputed later without running again
    r["trace"] = {"x_mm": (1000 * x[max(c - 5, 0):min(c + 61, t_end)]).round(4).tolist(),
                  "face_mm": (1000 * fz[max(c - 40, 0):min(c + 10, t_end)]).round(3).tolist(),
                  "x_from": max(c - 5, 0) - c, "face_from": max(c - 40, 0) - c}
    if fixture == "gauge":  # the plate's spring and damper give the support force (section 29.1)
        for key, w in WINDOWS.items():
            a, b = max(c - 1, 0), min(c + w, t_end - 1)
            r[key] = float(gauge_impulse(x, a, b, K, C))
            r[key + "_complete"] = bool(c + w <= t_end - 1)
        r["peak_force"] = float(K * max(0.0, -x[c:min(c + 7, t_end)].min()))
        if c + PUSH_TO <= t_end - 1:  # what the arm keeps pressing with 100-200 ms after contact
            r["push_force"] = float(gauge_impulse(x, c + PUSH_FROM, c + PUSH_TO, K, C) / ((PUSH_TO - PUSH_FROM + 1) * DT))
    else:  # the nail: driven depth 50 ms, 100 ms (the impact) and 0.5 s (impact and any pushing after it)
        r["nail_depth_50"] = float(-x[min(c + 3, t_end - 1)])
        r["nail_depth_100"] = float(-x[min(c + 6, t_end - 1)])
        r["nail_depth"] = float(-x[min(c + 30, t_end - 1)])
    return r


_PTS = {}


def _points(hammer: str) -> np.ndarray:
    if hammer not in _PTS:
        _PTS[hammer] = st.collision_points(st.HAMMERS[hammer])
    return _PTS[hammer]


_FACE = {}


def _face(hammer: str):
    """The collision vertices of the face (object y within 3 mm of the face) and the face's radius."""
    if hammer not in _FACE:
        hm = st.HAMMERS[hammer]
        p = _points(hammer)
        f = p[p[:, 1] < hm.face[1] + 0.003]
        _FACE[hammer] = (f, float(np.linalg.norm(f[:, [0, 2]] - np.asarray(hm.face)[[0, 2]], axis=1).max()))
    return _FACE[hammer]


def hammer_mass(hammer: str) -> float:
    """Total mass (kg) from the hammer's URDF, as the simulation loads it."""
    urdf = (st.REPO / "assets" / st.HAMMERS[hammer].urdf).read_text()
    return float(sum(float(m) for m in re.findall(r'<mass value="([^"]+)"', urdf)))


def gauge_impulse(x: np.ndarray, a: int, b: int, K: float, C: float) -> float:
    """Impulse of the gauge's support force (spring K, damper C) over steps a..b (section 29.1)."""
    return -K * x[a:b + 1].sum() * DT - C * (x[b] - x[a])


def mean_of(results, key):
    v = [r[key] for r in results if key in r and r[key] is not None]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)
