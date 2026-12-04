"""Strike reference traces for the force-task evaluation (README section 29). numpy only.

A strike, in world coordinates (z up), for a hammer from DexToolBench:
  hold   the hammer at the top pose (face down, straight above the contact point P) for `hold_s`
  swing  the face moves straight down along the surface normal, accelerating at `a_max` to the impact speed v*; the
         last `run_in` m before contact are at v*
  hit    the face reaches the contact point P at v*; from there the reference decelerates uniformly and stops `through`
         m past P (2 cm, the same as the released model's last pose goal with --beyond 0.02). The strike goes through
         the surface, as in Leo's tasks: a reference that stopped at the surface would show the timed policies a stop in
         their preview (0.1 / 0.25 / 0.5 s ahead) and they would slow down before contact, i.e. place the hammer instead
         of striking (README section 29.4)
  rest   the reference stays at the final pose for `rest_s`
The orientation stays the strike orientation throughout: a pure translation, so the head and the face move together
and the head never exceeds v*. (A first version tilted the head back 25 deg at the top and unwound the tilt during the
acceleration; at low v* that took only 0.07 s, an angular rate near 10 rad/s, and the head reached 0.41 m/s for a
0.2 m/s strike, outside what v4.1 was trained on. README section 29.3.)

The struck surface is horizontal (normal +z). At contact the hammer has the strike orientation: face normal pointing
down, handle direction taken from the bottoms of the human DexToolBench swing_down demos (where the policies already
reach in DexToolBench). By default P is the demos' mean face position at those bottoms; the fixture goes under P.

Per control step the trace gives the object pose (what pose-goal policies follow), the head point and its velocity
(what the timed task tracks: head = object origin + R * (head_x, 0, 0), as `head_offset` in velocity_env), the face
point, and the phase.
"""
import json
import re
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


def speed_profile(v_star: float, a_max: float, run_in: float, through: float):
    """Distance travelled by the face along the swing as a function of time, from rest to rest: accelerate at a_max to
    v*, `run_in` m at v*, contact, then a uniform deceleration that stops `through` m past the contact point.

    Returns (times of the phase boundaries, s(t), v(t)). s = 0 at the top; contact at s_c = d_acc + run_in."""
    d_acc = v_star ** 2 / (2 * a_max)
    t_acc = v_star / a_max
    s_c = d_acc + run_in
    t_c = t_acc + run_in / v_star
    a_stop = v_star ** 2 / (2 * through)
    t_end = t_c + v_star / a_stop

    def s(t):
        t = np.clip(t, 0.0, t_end)
        return np.where(t < t_acc, 0.5 * a_max * t ** 2,
                        np.where(t < t_c, d_acc + v_star * (t - t_acc),
                                 s_c + v_star * (t - t_c) - 0.5 * a_stop * (t - t_c) ** 2))

    def v(t):
        t = np.clip(t, 0.0, t_end)
        return np.where(t < t_acc, a_max * t, np.where(t < t_c, v_star, v_star - a_stop * (t - t_c)))

    return {"t_acc": t_acc, "t_contact": t_c, "t_end": t_end, "s_contact": s_c, "a_stop": a_stop}, s, v


def make_strike(hammer_name: str, contact=None, v_star: float = 0.3, a_max: float = 3.0, run_in: float = 0.06,
                through: float = 0.02, hold_s: float = 1.0, rest_s: float = 0.5, dt: float = DT) -> dict:
    """The strike trace, sampled every control step. Arrays over steps:
    obj_pos (T,3), obj_quat (T,4 xyzw), head (T,3), head_vel (T,3), face (T,3), phase (T,) str; plus scalars."""
    hm = HAMMERS[hammer_name]
    P = np.asarray(demo_bottoms(hm)["face"] if contact is None else contact, float)
    N = np.array([0.0, 0.0, 1.0])
    R0 = strike_rotation(hm)
    face_l = np.asarray(hm.face, float)
    head_l = np.array([hm.head_x, 0.0, 0.0])
    times, s_fn, v_fn = speed_profile(v_star, a_max, run_in, through)

    t_swing = np.arange(0.0, times["t_end"] + 1e-9, dt)
    n_hold, n_rest = int(round(hold_s / dt)), int(round(rest_s / dt))
    t_all = np.concatenate([np.zeros(n_hold), t_swing, np.full(n_rest, times["t_end"])])
    phase = np.array(["hold"] * n_hold + ["swing"] * len(t_swing) + ["rest"] * n_rest, dtype=object)
    s = s_fn(t_all)
    top = P + N * times["s_contact"]  # face point at the start
    face = top - N[None, :] * s[:, None]
    obj_pos = face - R0 @ face_l
    head = obj_pos + R0 @ head_l
    # head velocity by central differences of the sampled head (exact for the straight part)
    head_vel = np.gradient(head, dt, axis=0)
    head_vel[phase == "hold"] = 0.0
    head_vel[phase == "rest"] = 0.0
    sw = phase == "swing"
    hit_idx = int(n_hold + round(times["t_contact"] / dt))
    phase[n_hold:n_hold + len(t_swing)][t_swing >= times["t_contact"]] = "through"
    q0 = quat_from_matrix(R0)
    return {
        "hammer": hammer_name, "contact": P, "normal": N, "v_star": v_star, "a_max": a_max, "through": through, "dt": dt,
        "obj_pos": obj_pos, "obj_quat": np.repeat(q0[None], len(t_all), axis=0), "head": head,
        "head_vel": head_vel, "face": face, "face_speed": np.where(sw | (phase == "through"), v_fn(t_all), 0.0),
        "phase": phase, "hit_idx": hit_idx, "hit_time": n_hold * dt + times["t_contact"],
        "swing": times,  # phase boundaries in seconds from the start of the swing
    }


def collision_points(hammer: Hammer) -> np.ndarray:
    """Vertices (object frame) of the hammer's collision meshes, as the evaluation loads them (decomposed URDF)."""
    urdf = REPO / "assets" / hammer.urdf
    files = [f for f in re.findall(r'mesh filename="([^"]+)"', urdf.read_text()) if "collision" in f]
    pts = [[float(x) for x in line.split()[1:4]] for f in files for line in open(urdf.parent / f) if line.startswith("v ")]
    return np.asarray(pts)


def to_world(points: np.ndarray, pose) -> np.ndarray:
    pose = np.asarray(pose, float)
    return pose[:3] + points @ matrix_from_quat(pose[3:7]).T


def box_gap(points_world: np.ndarray, box_min, box_max) -> float:
    """Smallest distance from the points to an axis-aligned box (0 if any point is inside)."""
    d = np.maximum(np.maximum(np.asarray(box_min) - points_world, points_world - np.asarray(box_max)), 0.0)
    return float(np.linalg.norm(d, axis=1).min())


def fixture_box(fixture: str, contact) -> tuple:
    """Axis-aligned box of the fixture's struck part at rest (force_eval/assets): its top face is at the contact point."""
    P = np.asarray(contact, float)
    half, depth = {"gauge": (0.05, 0.012), "nail": (0.008, 0.004)}[fixture]
    return P - [half, half, depth], P + [half, half, 0.0]


def quat_slerp(q0, q1, t: float) -> np.ndarray:
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    c = float(np.dot(q0, q1))
    if c < 0:
        q1, c = -q1, -c
    if c > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(c)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def interp_pose(a, b, t: float) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.concatenate([a[:3] + t * (b[:3] - a[:3]), quat_slerp(a[3:7], b[3:7], t)])


def approach_goals(hammer_name: str, lift_pose, top_pose, rise: float = 0.10, spacing: float = 0.03) -> np.ndarray:
    """Pose goals from the lift pose to the strike's top pose that keep the hammer well above the fixture: straight up
    by `rise`, across to `rise` above the top pose while turning to its orientation, then straight down to it. Goals
    are placed so that no point of the hammer moves more than `spacing` between consecutive goals (DexToolBench hammer
    goals are ~4 cm apart). Returns the goals after the lift pose up to and including the top pose.

    Why: going from the lift pose straight to the top pose (two goals 17 cm apart) let the released policy swing the
    head low, and it hit the gauge plate's edge before the strike in 50-75% of the envs (README section 29.3)."""
    pts = collision_points(HAMMERS[hammer_name])
    lift, top = np.asarray(lift_pose, float), np.asarray(top_pose, float)
    up = lift + np.r_[0, 0, rise, 0, 0, 0, 0]
    above = top + np.r_[0, 0, rise, 0, 0, 0, 0]
    out = []
    for a, b in ((lift, up), (up, above), (above, top)):
        n = max(1, int(np.ceil(np.linalg.norm(to_world(pts, b) - to_world(pts, a), axis=1).max() / spacing)))
        while True:  # slerp is not linear in the points' motion: refine until every step is within spacing
            leg = [interp_pose(a, b, k / n) for k in range(n + 1)]
            if max(np.linalg.norm(to_world(pts, q) - to_world(pts, p), axis=1).max()
                   for p, q in zip(leg[:-1], leg[1:])) <= spacing:
                break
            n += 1
        out += leg[1:]
    return np.stack(out)


def pose_goals(trace: dict, spacing: float = 0.03, beyond: float = 0.0) -> np.ndarray:
    """Pose goals (x, y, z, qx, qy, qz, qw) for pose-only policies: the top pose, then poses along the swing such that
    no point of the hammer moves more than `spacing` between consecutive goals (DexToolBench hammer goals are ~4 cm
    apart), ending at the contact pose or `beyond` m past it along -normal (the strike "goes through"). The swing is
    resampled between control steps first (the face moves up to v* dt = 0.7 cm per step)."""
    pts = collision_points(HAMMERS[trace["hammer"]])
    hit = trace["hit_idx"]
    first = int(np.argmax(trace["phase"] != "hold"))
    poses = [np.r_[trace["obj_pos"][i], trace["obj_quat"][i]] for i in range(first, hit + 1)]
    dense = [poses[0]] + [interp_pose(a, b, k / 10) for a, b in zip(poses[:-1], poses[1:]) for k in range(1, 11)]
    W = [to_world(pts, q) for q in dense]
    goals, last = [dense[0]], W[0]
    for i in range(1, len(dense)):
        if np.linalg.norm(W[i] - last, axis=1).max() > spacing:
            goals.append(dense[i - 1])
            last = W[i - 1]
    end = np.r_[trace["obj_pos"][hit] - trace["normal"] * beyond, trace["obj_quat"][hit]]
    if np.linalg.norm(to_world(pts, end) - last, axis=1).max() < 0.5 * spacing and len(goals) > 1:
        goals.pop()  # avoid a very short last step
    return np.stack(goals + [end])
