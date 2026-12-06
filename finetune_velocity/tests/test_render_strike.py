"""CPU test of the offline strike renderer (render_strike_video.py, README section 34) on a synthetic recording: the
robot posed by forward kinematics of its URDF (bodies as Isaac Gym keeps them with collapse_fixed_joints), the hammer
moving down onto the gauge, the goal hammer, table and gauge. Checks mesh loading, the attachment of merged links,
the env choice rule and that frames (and, with ffmpeg, an mp4) are written.

    python finetune_velocity/tests/test_render_strike.py [frame.png]
"""
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "force_eval"))
import render_strike_video as rv  # noqa: E402

URDF = rv.REPO / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
Q0 = [-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308]


def mat_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def axis_angle(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def robot_fk(q):
    """World poses of the bodies Isaac Gym keeps (root + children of movable joints) for arm angles q."""
    root = ET.parse(URDF).getroot()
    joints = root.findall("joint")
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    names = {j.find("child").get("link") for j in joints}
    base = [l.get("name") for l in root.findall("link") if l.get("name") not in names][0]
    T = {base: np.eye(4)}
    keep = [base]
    stack = [base]
    while stack:
        p = stack.pop()
        for j in children.get(p, []):
            o = j.find("origin")
            Tj = rv.transform([float(v) for v in o.get("xyz", "0 0 0").split()],
                              [float(v) for v in o.get("rpy", "0 0 0").split()]) if o is not None else np.eye(4)
            c = j.find("child").get("link")
            M = T[p] @ Tj
            if j.get("type") in ("revolute", "continuous", "prismatic"):
                keep.append(c)
                ax = j.find("axis")
                a = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
                name = j.get("name")
                ang = q[int(name.split("_")[-1]) - 1] if name.startswith("iiwa14_joint_") else 0.3
                R = np.eye(4)
                R[:3, :3] = axis_angle(a, ang)
                M = M @ R
            T[c] = M
            stack.append(c)
    return keep, T


def synthetic(path, steps=40):
    keep, T = robot_fk(Q0)
    P = np.array([0.45, -0.55, 0.40])
    actors = [{"name": "robot", "bodies": keep, "index": list(range(len(keep))), "scale": 1.0}]
    nb = len(keep)
    actors += [{"name": "object", "bodies": ["mallet_hammer"], "index": [nb], "scale": 1.0},
               {"name": "goal_object", "bodies": ["mallet_hammer"], "index": [nb + 1], "scale": 1.0},
               {"name": "table_object", "bodies": ["box"], "index": [nb + 2], "scale": 1.0},
               {"name": "strike_fixture", "bodies": ["base", "plate"], "index": [nb + 3, nb + 4], "scale": 1.0}]
    B = nb + 5
    envs = 3
    origin = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], float)  # as if recorded in world coordinates
    poses = np.zeros((steps, envs, B, 7), np.float32)
    poses[..., 6] = 1.0
    for e in range(envs):
        for i, name in enumerate(keep):
            poses[:, e, i, :3] = T[name][:3, 3] + origin[e]
            poses[:, e, i, 3:] = mat_to_quat(T[name][:3, :3])
        for t in range(steps):
            z = P[2] + 0.25 * (1 - t / (steps - 1)) + 0.02
            poses[t, e, nb, :3] = [P[0] - 0.1, P[1], z]
            poses[t, e, nb + 1, :3] = [P[0] - 0.1, P[1], z - 0.01]
        poses[:, e, nb + 2, :3] = [0.0, -0.5, 0.15]
        poses[:, e, nb + 2, :3] += origin[e]
        poses[:, e, nb, :3] += origin[e]
        poses[:, e, nb + 1, :3] += origin[e]
        poses[:, e, nb + 3, :3] = P + origin[e]
        poses[:, e, nb + 4, :3] = P + origin[e]
    ref = np.stack([np.full(30, P[0]), np.full(30, P[1]), np.linspace(P[2] + 0.3, P[2] - 0.02, 30)], 1)
    meta = {"summary": {"speed": 0.4}, "dt": 1 / 60, "actors": actors, "robot_urdf": str(URDF),
            "object_urdf": ["/cluster/somewhere/assets/urdf/dextoolbench/hammer/mallet_hammer/mallet_hammer.urdf"],
            "object_scale": [1.0], "table_urdf": "urdf/table_narrow.urdf", "fixture": "gauge",
            "contact_point": P.tolist(), "ref_head": ref.tolist(), "ref_hit_idx": 25,
            "envs": [{"contact": True, "contact_speed": 0.30, "contact_step": 30},
                     {"contact": True, "contact_speed": 0.41, "contact_step": 31},
                     {"contact": True, "contact_speed": 0.20, "contact_step": 29}]}
    np.savez_compressed(path, poses=poses, meta=json.dumps(meta))
    return P, origin


def test_render(png=None):
    d = Path(tempfile.mkdtemp())
    P, origin = synthetic(d / "rec.npz")
    r = rv.Recording(d / "rec.npz", "synthetic")
    # env choice: errors |0.30-0.4|, |0.41-0.4|, |0.20-0.4| -> 0.1, 0.01, 0.2: the median is env 0
    assert r.env == 0 and "median" in r.rule, r.rule
    assert np.allclose(r.offset[1], origin[1], atol=1e-5), r.offset
    names = {p[0] for p in r.parts}
    assert {"robot", "object", "goal_object", "table_object", "strike_fixture"} <= names, names
    robot_links = sum(1 for p in r.parts if p[0] == "robot")
    tris, cols = r.triangles(10)
    print(f"    parts {len(r.parts)} (robot visuals {robot_links}), triangles per frame {len(tris)}")
    assert len(tris) < 60000 and np.isfinite(tris).all()
    # the hammer is where it was recorded (env offset removed)
    hb = [p for p in r.parts if p[0] == "object"][0]
    assert abs(r.poses[10, 0, hb[1], 2] - r.offset[0][2] - (P[2] + 0.25 * (1 - 10 / 39) + 0.02)) < 1e-5
    out = rv.render([r], d / "test.mp4", pre=0.1, post=0.05, slow=0.05, keep_frames=True, limit=8)
    frames = sorted(Path(tempfile.gettempdir()).glob("strike_frames_*/00000.png"), key=os.path.getmtime)
    assert frames, "no frame written"
    if png:
        import shutil
        shutil.copy(frames[-1], png)
    if rv.shutil.which("ffmpeg"):
        assert out.exists() and out.stat().st_size > 1000


if __name__ == "__main__":
    test_render(sys.argv[1] if len(sys.argv) > 1 else None)
    print("all 1 tests passed")
