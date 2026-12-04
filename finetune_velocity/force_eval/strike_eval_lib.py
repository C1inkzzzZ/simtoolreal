"""The numpy parts of the strike evaluation (run_strike_eval.py), testable without Isaac Gym
(finetune_velocity/tests/test_strike.py): the goals, the timed reference, and the per-env metrics from the recorded
states. README section 29."""
import numpy as np

import strike as st

DT = 1.0 / 60.0
WINDOWS = {"J50": 3, "J100": 6, "J300": 18}  # control steps after contact over which the gauge impulse is summed
TOUCH = 2e-4  # m of fixture travel that counts as contact (0.18 N on the gauge at K 900 N/m)
MOVE, END = 2, 3  # trajectory_env phases
TABLE_TOP = 0.38 + 0.15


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
    if fixture == "gauge":
        touch = x < -TOUCH
    else:  # the nail moves only above its hold force: a lighter touch is seen from the face position
        touch = (x < -TOUCH) | ((face[:, 2] <= P[2] + 0.003) & (horiz < 0.02))
    touch = touch.copy()
    touch[t_end:] = False
    first_touch = np.where(touch)[0]
    r["early_contact"] = bool(len(first_touch) and (not len(s_idx) or first_touch[0] < s_idx[0]))
    if len(first_touch):  # where things were at the first contact of all (diagnostics)
        k = int(first_touch[0])
        r["first_touch"] = {"step": k, "obj": obj[k, :3].tolist(), "face": face[k].tolist(), "palm": palm[k].tolist(),
                            "x_mm": float(1000 * x[k])}
    r["dropped"] = bool(len(s_idx) and (obj[s_idx[0]:t_end, 2] < TABLE_TOP + 0.03).any())
    c_idx = [int(k) for k in first_touch if len(s_idx) and k >= s_idx[0]]
    r["contact"] = bool(len(c_idx))
    if c_idx:
        c = c_idx[0]
        r["contact_step"] = c
        r["time_to_contact"] = (c - s_idx[0]) * DT
        r["face_offset_xy"] = float(horiz[c])
        r["face_height_at_contact"] = float(face[c, 2] - P[2])
        # normal speed of the face just before contact: finite difference of the face height over the step before the
        # contact step (the root velocity in the state may refer to the center of mass, not the frame origin)
        r["contact_speed"] = float((face[c - 2, 2] - face[c - 1, 2]) / DT) if c >= 2 else None
        vface = obj[c - 1, 7:10] + np.cross(obj[c - 1, 10:13], rf[c - 1])
        r["contact_speed_state"] = float(-vface[2])
        r["contact_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-(R[c] @ np.asarray(hm.face_normal))[2], -1, 1))))
        if fixture == "gauge":  # the plate's spring and damper give the support force (section 29.1)
            for key, w in WINDOWS.items():
                a, b = max(c - 1, 0), min(c + w, t_end - 1)
                r[key] = float(-K * x[a:b + 1].sum() * DT - C * (x[b] - x[a]))
                r[key + "_complete"] = bool(c + w <= t_end - 1)
            r["peak_force"] = float(K * max(0.0, -x[c:min(c + 7, t_end)].min()))
            push = x[c + 12:min(c + 31, t_end)]
            r["push_force"] = float(K * -push.mean()) if len(push) else None
        else:  # the nail: driven depth 50 ms, 100 ms (the impact; scored) and 0.5 s (impact and any pushing after it)
            r["nail_depth_50"] = float(-x[min(c + 3, t_end - 1)])
            r["nail_depth_100"] = float(-x[min(c + 6, t_end - 1)])
            r["nail_depth"] = float(-x[min(c + 30, t_end - 1)])
    return r


def mean_of(results, key):
    v = [r[key] for r in results if key in r and r[key] is not None]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)
