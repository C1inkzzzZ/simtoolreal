"""Render a strike video from recorded simulation states (README section 34). Offline: numpy, matplotlib, ffmpeg; no
Isaac Gym, no GPU.

`run_strike_eval.py --record <file>.npz` stores the pose of every rigid body (robot links, hand, hammer, goal hammer,
table, fixture) of the first envs at every control step (60 Hz). This script places each body's visual meshes from its
URDF (the robot's, the hammer's, the table's, the fixture's; links merged by Isaac Gym's collapse_fixed_joints are
attached to the recorded body they were merged into) at the recorded poses and draws them with flat shading. Nothing
is simulated, smoothed or interpolated here: every frame is one recorded control step. The reference hammer (the
policy's current goal) is drawn translucent; the reference path of the hammer head is dashed.

Which env is shown is fixed by a rule, not picked by eye: among the recorded envs that struck, the one whose contact
speed error |v_c - v*| is the median; if none struck, env 0. The caption says which.

    python finetune_velocity/force_eval/render_strike_video.py out.mp4 rec_released.npz:"released (pose goals)" \\
        rec_v43_v0.4.npz:"v4.3 (velocity goals)" [--pre 1.5 --post 0.6 --slow 0.4]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIXTURE_URDF = {"gauge": "gauge_plate.urdf", "nail": "nail_test.urdf"}
COLORS = {"robot": (0.80, 0.81, 0.83), "hand": (0.25, 0.26, 0.28), "object": (0.72, 0.30, 0.18),
          "goal_object": (0.20, 0.55, 0.95), "table_object": (0.82, 0.68, 0.50), "strike_fixture": (0.25, 0.45, 0.75)}
GHOST_ALPHA = 0.22


# ---------------------------------------------------------------------------------------------------------- geometry
def quat_to_mat(q):
    """(..., 4) xyzw -> (..., 3, 3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = rpy_to_mat(*rpy)
    T[:3, 3] = xyz
    return T


def load_stl(path):
    data = Path(path).read_bytes()
    n = int.from_bytes(data[80:84], "little") if len(data) >= 84 else 0
    if len(data) == 84 + 50 * n:  # binary
        rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
        tri = rec["v"].astype(np.float64)
    else:  # ascii
        vals = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
                if ln.strip().startswith("vertex")]
        tri = np.asarray(vals, dtype=np.float64).reshape(-1, 3, 3)
    V, F = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return V, F.reshape(-1, 3)


def load_obj(path):
    V, F = [], []
    for ln in Path(path).read_text(errors="ignore").splitlines():
        s = ln.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(c) for c in s[1:4]])
        elif s[0] == "f":
            idx = [int(c.split("/")[0]) for c in s[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64).reshape(-1, 3)


def box(size):
    sx, sy, sz = (s / 2 for s in size)
    V = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def cylinder(radius, length, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], 1)
    V = np.concatenate([np.c_[ring, np.full(n, -length / 2)], np.c_[ring, np.full(n, length / 2)],
                        [[0, 0, -length / 2], [0, 0, length / 2]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.asarray(F)


def sphere(radius, n=10):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    V = radius * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    F = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            F += [[a, c, d], [a, d, b]]
    return V, np.asarray(F)


def decimate(V, F, cell):
    """Vertex clustering: vertices in the same cell of a `cell`-metre grid are merged; faces that collapse vanish."""
    if cell <= 0 or len(F) == 0:
        return V, F
    key = np.floor(V / cell).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    newV = np.zeros((len(counts), 3))
    np.add.at(newV, inv, V)
    newV /= counts[:, None]
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = np.unique(np.sort(F2[ok], axis=1), axis=0) if ok.any() else F2[:0]
    return newV, F2


# -------------------------------------------------------------------------------------------------------------- URDF
def resolve_asset(path_str, fallback_dir=None):
    """A path from the recording (absolute on the cluster) -> this checkout: the part from 'assets/' or
    'finetune_velocity/' on, else relative to fallback_dir."""
    p = str(path_str).replace("package://", "")
    for anchor in ("assets/", "finetune_velocity/"):
        if anchor in p:
            q = REPO / p[p.index(anchor):]
            if q.exists():
                return q
    q = Path(p)
    if q.exists():
        return q
    if fallback_dir is not None and (Path(fallback_dir) / p).exists():
        return Path(fallback_dir) / p
    raise FileNotFoundError(path_str)


def urdf_visuals(urdf_path, bodies, cell):
    """Visual meshes of a URDF, each attached to one of the recorded `bodies` (link names after Isaac Gym's
    collapse_fixed_joints): [(body_name, link_name, V in the body frame, F)]. cell: the decimation grid (m), a number
    or a function of the link name."""
    urdf_path = Path(urdf_path)
    root = ET.parse(urdf_path).getroot()
    parent_of = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else (0, 0, 0))]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else (0, 0, 0))]
        parent_of[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("type"), transform(xyz, rpy))
    out = []
    for link in root.findall("link"):
        name = link.get("name")
        # walk up through fixed joints to the body this link was merged into
        T, cur = np.eye(4), name
        while cur not in bodies and cur in parent_of and parent_of[cur][1] == "fixed":
            par, _, Tj = parent_of[cur]
            T = Tj @ T
            cur = par
        if cur not in bodies:
            continue
        for vis in link.findall("visual"):
            o = vis.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else (0, 0, 0))]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else (0, 0, 0))]
            geo = vis.find("geometry")
            g = list(geo)[0]
            if g.tag == "mesh":
                f = urdf_path.parent / g.get("filename").replace("package://", "")
                if not f.exists():
                    f = resolve_asset(g.get("filename"), urdf_path.parent)
                V, F = load_stl(f) if f.suffix.lower() == ".stl" else load_obj(f)
                scale = [float(s) for s in g.get("scale", "1 1 1").split()]
                V = V * np.asarray(scale)
            elif g.tag == "box":
                V, F = box([float(s) for s in g.get("size").split()])
            elif g.tag == "cylinder":
                V, F = cylinder(float(g.get("radius")), float(g.get("length")))
            elif g.tag == "sphere":
                V, F = sphere(float(g.get("radius")))
            else:
                continue
            V, F = decimate(V, F, cell(name) if callable(cell) else cell)
            Tv = T @ transform(xyz, rpy)
            out.append((cur, name, V @ Tv[:3, :3].T + Tv[:3, 3], F))
    return out


# ------------------------------------------------------------------------------------------------------------- scene
class Recording:
    def __init__(self, path, label, detail=1.0):
        d = np.load(path, allow_pickle=False)
        self.poses = d["poses"]  # (T, envs, bodies, 7)
        self.meta = json.loads(str(d["meta"]))
        self.label = label
        m = self.meta
        self.v_star = float(m["summary"]["speed"])
        self.parts = []  # (actor name, body index, V (body frame), F, rgb, alpha)
        for a in m["actors"]:
            name = a["name"]
            urdf = self._urdf_of(name)
            if urdf is None:
                continue
            # decimation: coarse for the large smooth arm links, finer for the hand and the hammer, coarser ghost
            # detail: 1 = these cells, 0 = the URDF meshes at full resolution
            cell = {"robot": lambda link: detail * (0.015 if "iiwa14" in link else 0.006), "object": detail * 0.004,
                    "goal_object": detail * 0.008}.get(name, detail * 0.002)
            for body, link, V, F in urdf_visuals(urdf, set(a["bodies"]), cell):
                rgb = COLORS.get(name, (0.6, 0.6, 0.6))
                if name == "robot" and ("left" in link.lower() or "sharpa" in link.lower() or "hand" in link.lower()):
                    rgb = COLORS["hand"]
                alpha = GHOST_ALPHA if name == "goal_object" else 1.0
                V = V * float(a.get("scale", 1.0))
                self.parts.append((name, a["index"][a["bodies"].index(body)], V, F, rgb, alpha))
        fx = next((a for a in m["actors"] if a["name"] == "strike_fixture"), None)
        P = np.asarray(m["contact_point"])
        # recorded coordinates may include the env's origin: the fixture's base sits at P in env coordinates
        self.offset = (self.poses[0, :, fx["index"][0], :3] - P) if fx else np.zeros((self.poses.shape[1], 3))
        self.P = P
        self.ref_head = np.asarray(m["ref_head"])
        self.env = self._pick_env()

    def _urdf_of(self, name):
        m = self.meta
        try:
            if name == "robot":
                return resolve_asset(m["robot_urdf"] or
                                     "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf")
            if name in ("object", "goal_object"):
                return resolve_asset(m["object_urdf"][0])
            if name == "table_object":
                return resolve_asset("assets/" + m["table_urdf"])
            if name == "strike_fixture":
                return REPO / "finetune_velocity/force_eval/assets" / FIXTURE_URDF[m["fixture"]]
        except (FileNotFoundError, IndexError, KeyError) as e:
            print(f"[render] no URDF for actor {name}: {e}", file=sys.stderr)
        return None

    def _pick_env(self):
        envs = self.meta["envs"]
        struck = [(abs(e["contact_speed"] - self.v_star), i) for i, e in enumerate(envs)
                  if e.get("contact") and e.get("contact_speed") is not None]
        if not struck:
            self.rule = "no recorded env struck: env 0"
            return 0
        struck.sort()
        err, i = struck[(len(struck) - 1) // 2]
        self.rule = f"median speed error of {len(struck)} strikes: env {i}"
        return i

    def contact_step(self):
        e = self.meta["envs"][self.env]
        return e.get("contact_step") or (e.get("start_step", 0) + 60) or len(self.poses) - 1

    def events(self):
        """Steps of the episode's stages for the shown env: the hammer at rest on the table after the spawn drop,
        lifted 2 cm, start of the strike (MOVE phase of a timed run, top waypoint reached for a waypoint run), contact."""
        obj = next(a for a in self.meta["actors"] if a["name"] == "object")
        z = self.poses[:, self.env, obj["index"][0], 2]
        settle = next((t for t in range(1, len(z) - 5) if abs(z[t] - z[t + 5]) < 1e-3), 0)
        lifted = np.where(z[settle:] > z[settle] + 0.02)[0]
        e = self.meta["envs"][self.env]
        c = self.contact_step()
        return {"settle": settle, "lift": settle + int(lifted[0]) if len(lifted) else c,
                "start": e.get("start_step") or c, "contact": c, "obj_body": obj["index"][0]}

    def stage(self, t):
        ev = self.events()
        if t < ev["lift"]:
            return "1/4 grasp the hammer on the table"
        if t < ev["start"]:
            return "2/4 lift it and carry it to the start pose"
        if t < ev["contact"]:
            return "3/4 strike at the commanded speed"
        return "4/4 contact"

    def goal_pos(self, t, bi):
        """Position of the goal hammer at frame t.

        The goal_object actor is only written to the simulator when a goal is (re)set, so during a timed block it
        stays at the block's start pose while the policy is given a reference that moves every control step
        (goal_states / _ref in timed_trajectory_env.py). For timed runs we therefore show the reference the policy
        sees: the actor's pose at the start of the MOVE phase, shifted along the recorded reference head path
        (ref_head, one entry per control step; MOVE starts where the reference starts to move). The reference keeps
        the hammer's orientation fixed, so only the position changes. Waypoint runs (the released policy) show the
        actor as recorded: there the actor is the goal the policy sees."""
        st = self.poses[t, self.env]
        e = self.meta["envs"][self.env]
        s0 = e.get("start_step")
        if self.meta["summary"].get("kind") != "timed" or s0 is None or t < s0:
            return st[bi, :3]
        g = self.poses[:, self.env, bi, :3]
        moved = np.where(np.linalg.norm(np.diff(g[s0:], axis=0), axis=1) > 1e-6)[0]
        if len(moved) and t > s0 + moved[0]:  # the next goal has been written: back to the actor
            return st[bi, :3]
        ref = self.ref_head
        n_hold = int(np.argmax(np.linalg.norm(np.diff(ref, axis=0), axis=1) > 1e-7))
        i = int(np.clip(n_hold + (t - s0), 0, len(ref) - 1))
        return g[s0] + (ref[i] - ref[n_hold])

    def triangles(self, t):
        """World triangles (n, 3, 3), colors (n, 4) and normals of frame t of the shown env."""
        st = self.poses[t, self.env]
        tris, cols = [], []
        for name, bi, V, F, rgb, alpha in self.parts:
            R = quat_to_mat(st[bi, 3:7].astype(np.float64))
            pos = self.goal_pos(t, bi) if name == "goal_object" else st[bi, :3]
            W = V @ R.T + pos - self.offset[self.env]
            tris.append(W[F])
            cols.append(np.tile([*rgb, alpha], (len(F), 1)))
        return np.concatenate(tris), np.concatenate(cols)


FILL = np.array([-0.6, 0.5, 0.3]) / np.linalg.norm([-0.6, 0.5, 0.3])


def shade(tris, cols, light):
    """Flat shading: ambient + a key light + a weaker fill light from the other side (two-sided faces)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(min=1e-12)
    k = 0.28 + 0.62 * np.abs(n @ light) + 0.22 * np.abs(n @ FILL)
    out = cols.copy()
    out[:, :3] = (cols[:, :3] * k[:, None]).clip(0, 1)
    return out


def render(recs, out, pre=1.5, post=0.6, slow=0.4, slow_factor=4, fps=30, size=5.0, keep_frames=False, limit=None,
           half=0.20, elev=18.0, lift=0.10, zoom=1.35, dpi=180, episode=False, speed=1.0, wide=False, aspect=0.95):
    """episode=False: real time from `pre` s before contact to `post` s after it, then `slow` s around contact
    slowed down `slow_factor` times. episode=True: from the hammer at rest on the table (start of the episode) to
    `post` s after contact, played at `speed` x real time, then the same slow motion; wider view that also shows
    where the hammer was picked up, and a label naming the stage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    dt = float(recs[0].meta["dt"])
    step_rt = max(1, round(1.0 / (dt * fps)))  # recorded steps per output frame in real time
    plan = []  # (offset in steps from contact, slow?)
    if episode:
        k0 = min(r.events()["settle"] - r.contact_step() for r in recs)
        n_frames = int((round(post / dt) - k0) * dt * fps / speed)
        for f in range(n_frames + 1):
            plan.append((k0 + int(round(f * speed / (fps * dt))), False))
    else:
        for k in range(-round(pre / dt), round(post / dt) + 1, step_rt):
            plan.append((k, False))
    reps = max(1, round(slow_factor * step_rt))  # frames per recorded step in slow motion
    if slow > 0:  # --slow 0: no slow-motion replay
        for k in range(-round(slow / 2 / dt), round(slow / 2 / dt) + 1):
            plan += [(k, True)] * reps
    if limit:
        plan = plan[:limit]
    tmp = Path(tempfile.mkdtemp(prefix="strike_frames_"))
    fig = plt.figure(figsize=(size * len(recs), size * aspect), dpi=dpi)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.06, top=0.86, wspace=0.0)
    axes = [fig.add_subplot(1, len(recs), i + 1, projection="3d") for i in range(len(recs))]
    # camera per panel: centred above the contact point, looking across the robot -> fixture line
    views = []
    for r in recs:
        robot = next(a for a in r.meta["actors"] if a["name"] == "robot")
        base = r.poses[0, r.env, robot["index"][0], :3] - r.offset[r.env]
        d = r.P[:2] - base[:2]
        azim = math.degrees(math.atan2(d[1], d[0])) - 90.0
        centre = r.P + np.array([0.0, 0.0, lift])
        if episode:  # also show where the hammer lay on the table
            start = r.poses[r.events()["settle"], r.env, r.events()["obj_body"], :3] - r.offset[r.env]
            centre = 0.5 * (start + r.P) + np.array([0.0, 0.0, lift])
        if wide:  # the whole scene: robot from its base, table, hammer, gauge
            centre = 0.5 * (base + r.P) + np.array([0.0, 0.0, lift])
        views.append((azim, centre))
    light = np.array([0.3, -0.4, 0.86])
    light /= np.linalg.norm(light)
    last = None
    for f, (k, is_slow) in enumerate(plan):
        if last == (k, is_slow) and f > 0:
            shutil.copy(tmp / f"{f - 1:05d}.png", tmp / f"{f:05d}.png")
            continue
        last = (k, is_slow)
        for ax, r, (azim, centre) in zip(axes, recs, views):
            ax.cla()
            ax.computed_zorder = False  # reference path and contact point drawn over the meshes
            t = int(np.clip(r.contact_step() + k, 0, len(r.poses) - 1))
            tris, cols = r.triangles(t)
            fc = shade(tris, cols, light)
            ec = fc.copy()
            ec[ec[:, 3] < 1, 3] = 0.0  # no edges on the translucent goal hammer (they would stack into a mesh)
            ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, edgecolors=ec, linewidths=0.2,
                                                 zsort="average"))
            ref = r.ref_head
            ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "--", color=(0.1, 0.5, 0.1), lw=1.0)
            ax.scatter([r.P[0]], [r.P[1]], [r.P[2]], color=(0.8, 0.1, 0.1), s=12)
            h = half
            ax.set_xlim(centre[0] - h, centre[0] + h)
            ax.set_ylim(centre[1] - h, centre[1] + h)
            ax.set_zlim(centre[2] - h * 0.85, centre[2] + h * 0.85)
            ax.set_box_aspect((1, 1, 0.85), zoom=zoom)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            e = r.meta["envs"][r.env]
            vc = e.get("contact_speed")
            ax.set_title(f"{r.label}\ncommanded v* = {r.v_star:.2f} m/s, contact speed "
                         f"{'%.2f m/s' % vc if vc is not None else 'no strike'}\n{r.rule}", fontsize=10, pad=0)
            if episode and not is_slow:
                label = f"t = {t * dt:.2f} s from the start" + ("" if speed == 1 else f"   (x{speed:g} speed)") + \
                        f"\n{r.stage(t)}"
            else:
                label = f"t = {k * dt:+.2f} s from contact" + ("   (slow motion x1/%d)" % slow_factor if is_slow else "")
            ax.text2D(0.03, 0.92, label, va="top",
                      transform=ax.transAxes, fontsize=10, zorder=100,
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2),
                      color=(0.75, 0.1, 0.1) if is_slow else (0.1, 0.1, 0.1))
        fig.text(0.5, 0.01, "Rendered offline from recorded Isaac Gym simulation states (60 Hz).\n"
                 "Translucent blue: the policy's current goal pose; dashed: reference path of the hammer head; "
                 "red dot: contact point", ha="center", fontsize=7, color=(0.3, 0.3, 0.3))
        fig.savefig(tmp / f"{f:05d}.png")
        for txt in fig.texts[:]:
            txt.remove()
        if f % 20 == 0:
            print(f"[render] frame {f + 1}/{len(plan)}", flush=True)
    plt.close(fig)
    out = Path(out)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(out)], check=True)
        print(f"[render] wrote {out} ({len(plan)} frames at {fps} fps)")
    else:
        print(f"[render] no ffmpeg: frames left in {tmp}")
        keep_frames = True
    if not keep_frames:
        shutil.rmtree(tmp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("recordings", nargs="+", help="file.npz[:label]")
    ap.add_argument("--pre", type=float, default=1.5, help="seconds before contact, real time")
    ap.add_argument("--post", type=float, default=0.6, help="seconds after contact, real time")
    ap.add_argument("--slow", type=float, default=0.4, help="seconds around contact replayed in slow motion")
    ap.add_argument("--slow-factor", type=int, default=4)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--env", type=int, default=None, help="show this env instead of the median-error one")
    ap.add_argument("--half", type=float, default=0.20, help="half width of the view box (m)")
    ap.add_argument("--elev", type=float, default=18.0)
    ap.add_argument("--lift", type=float, default=0.10, help="height of the view centre above the contact point (m)")
    ap.add_argument("--zoom", type=float, default=1.35)
    ap.add_argument("--detail", type=float, default=0.0,
                    help="mesh decimation: 0 = full URDF meshes, 1 = coarse (fast previews)")
    ap.add_argument("--dpi", type=int, default=180)
    ap.add_argument("--episode", action="store_true",
                    help="play the whole episode from the hammer at rest on the table (grasp, lift, strike)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed of the real-time part (--episode)")
    ap.add_argument("--size", type=float, default=5.0, help="panel size (inches)")
    ap.add_argument("--wide", action="store_true", help="view of the whole scene: robot from its base, table, hammer, gauge (no floor: the table is a "
                         "box that the simulation holds 23 cm above the robot's base plane)")
    ap.add_argument("--aspect", type=float, default=0.95, help="figure height / width per panel")
    ap.add_argument("--limit", type=int, default=None, help="render only the first N frames (preview)")
    args = ap.parse_args()
    recs = []
    for spec in args.recordings:
        path, _, label = spec.partition(":")
        r = Recording(path, label or Path(path).stem, detail=args.detail)
        if args.env is not None:
            r.env, r.rule = args.env, f"env {args.env} (chosen by hand)"
        recs.append(r)
    render(recs, args.out, args.pre, args.post, args.slow, args.slow_factor, args.fps, limit=args.limit,
           half=args.half, elev=args.elev, zoom=args.zoom, dpi=args.dpi, lift=args.lift, episode=args.episode, speed=args.speed, wide=args.wide, aspect=args.aspect,
           size=args.size)


if __name__ == "__main__":
    main()
