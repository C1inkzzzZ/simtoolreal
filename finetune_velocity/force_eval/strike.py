"""Strike reference traces for the force-task evaluation (README section 29). numpy only.

A strike, in world coordinates (z up), for a hammer from DexToolBench:
  hold   the hammer at the top pose (head raised and tilted back) for `hold_s`
  swing  the face moves straight down along the surface normal; the hammer tilts from `tilt_deg` back to 0 while it
         accelerates at `a_max` to the impact speed v*; the last `run_in` m before contact are at v* with no tilt
  hit    the face reaches the contact point P at v* and the reference keeps going `follow` m past it (the strike is meant
         to go through, as in Leo's tasks), then decelerates at `a_max` to rest
  rest   the reference stays at the final pose for `rest_s`

The struck surface is horizontal (normal +z). At contact the hammer has the strike orientation: face normal pointing
down, handle direction taken from the bottoms of the human DexToolBench swing_down demos (where the policies already
reach in DexToolBench). By default P is the demos' mean face position at those bottoms; the fixture goes under P.

Per control step the trace gives the object pose (what pose-goal policies follow), the head point and its velocity
(what the timed task tracks: head = object origin + R * (head_x, 0, 0), as `head_offset` in velocity_env), the face
point, and the phase.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np

DT = 1.0 / 60.0


@dataclass(frozen=True)
class Hammer:
    name: str
    urdf: str  # decomposed collision, as the DexToolBench evaluation loads it
    head_x: float  # head center along the object x axis (handle axis); the tracked head point
    face: tuple  # face center in the object frame (the -y end of the head)
    face_normal: tuple  # outward face normal in the object frame


# Geometry read from the meshes (assets/urdf/dextoolbench/hammer/*/*.obj): the handle runs along x, the head sits at the
# +x end and spans y; in the human swing_down demos the object y axis points up at every swing bottom, so the -y end of
# the head is the striking face.
HAMMERS: Dict[str, Hammer] = {
    "claw_hammer": Hammer("claw_hammer", "urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf",
                          head_x=0.126, face=(0.126, -0.038, 0.0), face_normal=(0.0, -1.0, 0.0)),
    "mallet_hammer": Hammer("mallet_hammer", "urdf/dextoolbench/hammer/mallet_hammer/mallet_hammer_decomposed.urdf",
                            head_x=0.207, face=(0.207, -0.046, 0.0), face_normal=(0.0, -1.0, 0.0)),
}

REPO = Path(__file__).resolve().parents[2]


def demo_bottoms(hammer: Hammer, task: str = "swing_down", within: float = 0.015) -> dict:
    """The swing bottoms of a human DexToolBench demo: goals where the face is at a local minimum of height within
    `within` m of the lowest one. Returns the mean face position there and the mean horizontal handle direction (the
    object x axis), which set where the fixture goes and the strike orientation."""
    g = np.array(json.loads((REPO / "dextoolbench/trajectories/hammer" / hammer.name / f"{task}.json").read_text())["goals"])
    Rs = np.stack([matrix_from_quat(q) for q in g[:, 3:]])
    face = g[:, :3] + Rs @ np.asarray(hammer.face, float)
    z = face[:, 2]
    mins = [i for i in range(1, len(z) - 1) if z[i] <= z[i - 1] and z[i] <= z[i + 1] and z[i] <= z.min() + within]
    x = Rs[mins, :, 0].mean(axis=0)
    x[2] = 0.0
    return {"idx": mins, "face": face[mins].mean(axis=0), "handle_dir": x / np.linalg.norm(x)}


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(3)
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        w = (R[k, j] - R[j, k]) / s
        x, y, z = q
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def matrix_from_quat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def strike_rotation(hammer: Hammer) -> np.ndarray:
    """Object orientation at contact: face normal straight down, handle along the demo's (horizontal) direction."""
    x = demo_bottoms(hammer)["handle_dir"]
    n_obj = np.asarray(hammer.face_normal, float)
    assert np.allclose(n_obj, (0, -1, 0)), "only -y faces are set up"
    y = np.array([0.0, 0.0, 1.0])  # object -y (the face normal) points down
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def speed_profile(v_star: float, a_max: float, run_in: float, follow: float):
    """Distance travelled by the face along the swing as a function of time, from rest to rest.

    Returns (times of the phase boundaries, function s(t)). s = 0 at the top; contact at s_c = d_acc + run_in."""
    d_acc = v_star ** 2 / (2 * a_max)
    t_acc = v_star / a_max
    s_c = d_acc + run_in
    t_c = t_acc + run_in / v_star
    t_f = t_c + follow / v_star
    t_end = t_f + t_acc

    def s(t):
        t = np.clip(t, 0.0, t_end)
        return np.where(t < t_acc, 0.5 * a_max * t ** 2,
                        np.where(t < t_f, d_acc + v_star * (t - t_acc),
                                 s_c + follow + v_star * (t - t_f) - 0.5 * a_max * (t - t_f) ** 2))

    def v(t):
        t = np.clip(t, 0.0, t_end)
        return np.where(t < t_acc, a_max * t, np.where(t < t_f, v_star, v_star - a_max * (t - t_f)))

    return {"t_acc": t_acc, "t_contact": t_c, "t_follow": t_f, "t_end": t_end, "s_contact": s_c}, s, v


def make_strike(hammer_name: str, contact=None, v_star: float = 0.3, a_max: float = 3.0, run_in: float = 0.06,
                follow: float = 0.02, tilt_deg: float = 25.0, hold_s: float = 1.0, rest_s: float = 0.5,
                dt: float = DT) -> dict:
    """The strike trace, sampled every control step. Arrays over steps:
    obj_pos (T,3), obj_quat (T,4 xyzw), head (T,3), head_vel (T,3), face (T,3), phase (T,) str; plus scalars."""
    hm = HAMMERS[hammer_name]
    P = np.asarray(demo_bottoms(hm)["face"] if contact is None else contact, float)
    N = np.array([0.0, 0.0, 1.0])
    R0 = strike_rotation(hm)
    face_l = np.asarray(hm.face, float)
    head_l = np.array([hm.head_x, 0.0, 0.0])
    # tilt: the head raised back about the horizontal axis normal to the handle, pivoting about the face point
    tilt_axis = np.cross(N, R0[:, 0])
    times, s_fn, v_fn = speed_profile(v_star, a_max, run_in, follow)
    t_tilt_end = max(times["t_contact"] - run_in / v_star, 1e-6)  # tilt is gone when the run-in starts

    t_swing = np.arange(0.0, times["t_end"] + 1e-9, dt)
    n_hold, n_rest = int(round(hold_s / dt)), int(round(rest_s / dt))
    t_all = np.concatenate([np.zeros(n_hold), t_swing, np.full(n_rest, times["t_end"])])
    phase = np.array(["hold"] * n_hold + ["swing"] * len(t_swing) + ["rest"] * n_rest, dtype=object)
    s = s_fn(t_all)
    top = P + N * times["s_contact"]  # face point at the start
    face = top - N[None, :] * s[:, None]
    # tilt angle: tilt_deg at the top, easing (cosine) to 0 at the run-in start
    u = np.clip(t_all / t_tilt_end, 0.0, 1.0)
    tilt = np.radians(tilt_deg) * 0.5 * (1 + np.cos(np.pi * u))
    Rs = np.stack([axis_angle(tilt_axis, a) @ R0 for a in tilt])
    obj_pos = face - np.einsum("tij,j->ti", Rs, face_l)
    head = obj_pos + np.einsum("tij,j->ti", Rs, head_l)
    # head velocity by central differences of the sampled head (exact for the straight part)
    head_vel = np.gradient(head, dt, axis=0)
    head_vel[phase == "hold"] = 0.0
    head_vel[phase == "rest"] = 0.0
    sw = phase == "swing"
    hit_idx = int(n_hold + round(times["t_contact"] / dt))
    phase[n_hold:n_hold + len(t_swing)][t_swing >= times["t_contact"]] = "through"
    return {
        "hammer": hammer_name, "contact": P, "normal": N, "v_star": v_star, "a_max": a_max, "dt": dt,
        "obj_pos": obj_pos, "obj_quat": np.stack([quat_from_matrix(R) for R in Rs]), "head": head,
        "head_vel": head_vel, "face": face, "face_speed": np.where(sw | (phase == "through"), v_fn(t_all), 0.0),
        "phase": phase, "hit_idx": hit_idx, "hit_time": n_hold * dt + times["t_contact"],
        "swing": times,  # phase boundaries in seconds from the start of the swing
    }


def pose_goals(trace: dict, spacing: float = 0.03, beyond: float = 0.0) -> np.ndarray:
    """Pose goals (x, y, z, qx, qy, qz, qw) for pose-only policies: the top pose, then poses along the swing every
    `spacing` m of travel of the face or the object origin, whichever is larger (consecutive DexToolBench hammer goals are ~4 cm apart: 0.13 m/s mean head speed, 1/3 s
    apart), ending at the contact pose or `beyond` m past it along -normal (the strike "goes through")."""
    hit = trace["hit_idx"]
    first = int(np.argmax(trace["phase"] != "hold"))
    # travel of whichever moves more, the face or the object origin (the tilt swings the handle end)
    step = np.maximum(np.linalg.norm(np.diff(trace["face"][first:hit + 1], axis=0), axis=1),
                      np.linalg.norm(np.diff(trace["obj_pos"][first:hit + 1], axis=0), axis=1))
    d = np.concatenate([[0.0], np.cumsum(step)])
    idx = [first]
    for i in range(1, len(d) - 1):
        if d[i] - d[idx[-1] - first] >= spacing and d[-1] - d[i] >= 0.5 * spacing:
            idx.append(first + i)
    goals = [np.concatenate([trace["obj_pos"][i], trace["obj_quat"][i]]) for i in idx]
    last = np.concatenate([trace["obj_pos"][hit] - trace["normal"] * beyond, trace["obj_quat"][hit]])
    return np.stack(goals + [last])
