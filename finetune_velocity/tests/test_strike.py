"""Tests of the strike reference traces (finetune_velocity/force_eval/strike.py). numpy only:
    python finetune_velocity/tests/test_strike.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "force_eval"))
import strike as st  # noqa: E402
import strike_eval_lib as lib  # noqa: E402


def test_demo_bottoms():
    for name, hm in st.HAMMERS.items():
        b = st.demo_bottoms(hm)
        assert len(b["idx"]) >= 2, b["idx"]
        assert abs(np.linalg.norm(b["handle_dir"]) - 1) < 1e-9 and b["handle_dir"][2] == 0
        assert 0.55 < b["face"][2] < 0.65, b["face"]
        print(f"    {name}: bottoms {b['idx']}, face {np.round(b['face'], 3)}, handle {np.round(b['handle_dir'], 3)}")


def test_strike_geometry_and_speed():
    for name in st.HAMMERS:
        for v in (0.2, 0.3, 0.4):
            tr = st.make_strike(name, v_star=v, a_max=3.0)
            h, P = tr["hit_idx"], tr["contact"]
            R = st.matrix_from_quat(tr["obj_quat"][h])
            n_world = R @ np.asarray(st.HAMMERS[name].face_normal)
            assert np.allclose(n_world, [0, 0, -1], atol=1e-6), n_world  # face points straight down at contact
            assert np.linalg.norm(tr["face"][h] - P) < v * tr["dt"] + 1e-9  # the face is at P within one step
            fv = np.gradient(tr["face"], tr["dt"], axis=0)
            assert abs(np.linalg.norm(fv[h - 1]) - v) < 1e-6  # at v* up to contact (the stop starts at contact)
            assert np.allclose(tr["head_vel"][h - 1], fv[h - 1], atol=1e-6)  # pure translation: head moves as the face
            acc = np.gradient(fv, tr["dt"], axis=0)
            a_stop = v ** 2 / (2 * 0.02)
            assert np.linalg.norm(acc, axis=1).max() <= max(3.0, a_stop) * 1.6 + 1e-6  # (finite differences at corners)
            assert np.allclose(tr["obj_quat"], tr["obj_quat"][0])  # a pure translation: no rotation anywhere
            hv = np.linalg.norm(tr["head_vel"], axis=1)
            assert hv.max() <= v + 1e-6, hv.max()  # the head never exceeds v* (v4.1 was trained up to 0.4 m/s)
            assert np.allclose(tr["face"][:, :2], P[:2])  # straight down onto P
            assert abs(tr["face"][-1][2] - (P[2] - 0.02)) < 1e-9  # stops 2 cm past the surface ...
            g = st.pose_goals(tr, beyond=0.02)  # ... where the released model's last goal (--beyond 0.02) is
            assert np.allclose(g[-1, :3], tr["obj_pos"][-1], atol=1e-9)
            fz = tr["face"][:, 2]
            assert np.all(np.diff(fz[h:]) <= 1e-12) and np.all(np.diff(fz[:h + 1]) <= 1e-12)  # never moves back up
    tr = st.make_strike("claw_hammer", v_star=0.3)
    print(f"    claw, 0.3 m/s: {len(tr['phase'])} steps, contact at {tr['hit_time']:.2f} s (step {tr['hit_idx']}), "
          f"top {tr['face'][0][2] - tr['contact'][2]:.3f} m above contact")


def test_pose_goals():
    tr = st.make_strike("mallet_hammer", v_star=0.3)
    g0 = st.pose_goals(tr)
    g2 = st.pose_goals(tr, beyond=0.02)
    h = tr["hit_idx"]
    assert np.allclose(g0[-1, :3], tr["obj_pos"][h]) and np.allclose(g2[-1, :3], tr["obj_pos"][h] - [0, 0, 0.02])
    assert np.allclose(g0[0, :3], tr["obj_pos"][0])  # starts at the top pose
    assert all(np.isclose(np.linalg.norm(q), 1) for q in g0[:, 3:])
    pts = st.collision_points(st.HAMMERS["mallet_hammer"])
    step = [np.linalg.norm(st.to_world(pts, b) - st.to_world(pts, a), axis=1).max() for a, b in zip(g0[:-1], g0[1:])]
    assert max(step) <= 0.03 + 1e-9 and min(step) >= 0.015, step
    print(f"    {len(g0)} pose goals, largest hammer point motion between them {np.round(step, 3)} m")


def _lift_pose(name):
    import json
    d = json.loads((st.REPO / "dextoolbench/trajectories/hammer" / name / "swing_down.json").read_text())
    return np.asarray(d["goals"][0], float)


def test_approach_clearance():
    """From the lift pose to the top pose the hammer (its collision meshes) stays >= 5 cm from the fixture, also
    between goals (poses interpolated as the goals are); consecutive goals move no hammer point by more than 3 cm."""
    for name in st.HAMMERS:
        pts = st.collision_points(st.HAMMERS[name])
        for v in (0.2, 0.3, 0.4):
            tr = st.make_strike(name, v_star=v)
            top = np.concatenate([tr["obj_pos"][0], tr["obj_quat"][0]])
            path = np.concatenate([_lift_pose(name)[None], st.approach_goals(name, _lift_pose(name), top)])
            assert np.allclose(path[-1], top)
            for fixture in ("gauge", "nail"):
                box = st.fixture_box(fixture, tr["contact"])
                gaps = [st.box_gap(st.to_world(pts, st.interp_pose(a, b, t)), *box)
                        for a, b in zip(path[:-1], path[1:]) for t in np.linspace(0, 1, 11)]
                assert min(gaps) >= 0.05, (name, v, fixture, min(gaps))
            step = [np.linalg.norm(st.to_world(pts, b) - st.to_world(pts, a), axis=1).max()
                    for a, b in zip(path[:-1], path[1:])]
            assert max(step) <= 0.03 + 1e-9, max(step)
        print(f"    {name}: {len(path) - 1} approach goals, min gap to the plate {min(gaps) * 100:.1f} cm")


def test_face_hits_first():
    """Along the strike reference, nothing touches the fixture before the contact step, and at contact the lowest
    hammer points are the face (object y at the face), over the struck part."""
    for name, hm in st.HAMMERS.items():
        pts = st.collision_points(hm)
        tr = st.make_strike(name, v_star=0.3)
        h, P = tr["hit_idx"], tr["contact"]
        for fixture in ("gauge", "nail"):
            box = st.fixture_box(fixture, P)
            pre = [st.box_gap(st.to_world(pts, np.r_[tr["obj_pos"][i], tr["obj_quat"][i]]), *box) for i in range(h - 1)]
            assert min(pre) > 0.0, (name, fixture, min(pre))
        W = st.to_world(pts, np.r_[tr["obj_pos"][h], tr["obj_quat"][h]])
        low = W[:, 2] < W[:, 2].min() + 0.002
        assert abs(W[:, 2].min() - P[2]) < 0.003, W[:, 2].min() - P[2]
        assert pts[low][:, 1].max() < hm.face[1] + 0.003, pts[low][:, 1].max()  # only face points are lowest
        assert np.abs(W[low][:, :2] - P[:2]).max() < 0.05  # and they lie over the 10 cm gauge plate


def _demo(name):
    import json
    return json.loads((st.REPO / "dextoolbench/trajectories/hammer" / name / "swing_down.json").read_text())


def test_build_goals_and_reference():
    for name in st.HAMMERS:
        tr = st.make_strike(name, v_star=0.3)
        top = np.r_[tr["obj_pos"][0], tr["obj_quat"][0]]
        g, i_top = lib.build_goals("pose", name, tr, _demo(name), beyond=0.02)
        assert np.allclose(g[0], _demo(name)["goals"][0]) and np.allclose(g[i_top], top)
        assert np.allclose(g[-1, :3], tr["obj_pos"][tr["hit_idx"]] - [0, 0, 0.02])  # last goal 2 cm past contact
        gt, it = lib.build_goals("timed", name, tr, _demo(name))
        assert it == len(gt) - 1 and np.allclose(gt[-1], top)  # timed: the top pose is the last fixed goal
        assert np.allclose(gt, g[:len(gt)])
        gd, idd = lib.build_goals("pose", name, tr, _demo(name), goals_mode="dtb")
        assert idd is None and len(gd) == len(_demo(name)["goals"])
        ref = lib.timed_reference(tr)
        wt = np.asarray(ref["wp_time"])
        assert np.allclose(ref["start_pos"], top[:3]) and abs(wt[0] - tr["dt"]) < 1e-9 and np.all(np.diff(wt) > 0)
        assert len(wt) <= 192  # k_max of the timed task
        assert np.allclose(ref["wp_vel"][-1], 0) and np.allclose(ref["wp_pos"][-1], tr["obj_pos"][-1])
        hit = ref["contact_time"]
        assert abs(hit - (tr["hit_idx"] - np.argmax(tr["phase"] != "hold")) * tr["dt"]) < 1e-9
        print(f"    {name}: {len(g)} pose goals (top = {i_top}), {len(gt)} timed static goals, {len(wt)} reference "
              f"waypoints over {wt[-1]:.2f} s, contact at {hit:.2f} s")


def test_env_metrics():
    """A made-up episode: lift at step 50, top at 200, the face moves down at 0.3 m/s and hits the gauge at step 300."""
    name, K, C = "mallet_hammer", 900.0, 2 * np.sqrt(900.0 * 0.5)
    hm = st.HAMMERS[name]
    tr = st.make_strike(name, v_star=0.3)
    P, q = tr["contact"], tr["obj_quat"][0]
    T, c, dt = 600, 300, lib.DT
    face_l = st.matrix_from_quat(q) @ np.asarray(hm.face)
    fz = np.full(T, P[2] + 0.075)
    fz[200:c] = P[2] + 0.3 * dt * (c - np.arange(200, c))  # 0.3 m/s down, at P at step c
    fz[c:] = P[2] - 0.002
    obj = np.zeros((T, 13))
    obj[:, :3] = np.stack([np.full(T, P[0]), np.full(T, P[1]), fz], axis=1) - face_l
    obj[:, 3:7] = q
    obj[199:c, 9] = -0.3  # state velocity (unused for the main metric)
    x = np.zeros(T)
    x[c:c + 20] = -0.004 * np.exp(-np.arange(20) / 5.0)
    succ = np.zeros(T)
    succ[50:] = 1
    succ[200:] = 5
    common = dict(kind="pose", fixture="gauge", hammer=name, P=P, idx_top=4, n_goals=8, K=K, C=C, x=x, obj=obj,
                  succ=succ, phase=np.zeros(T), kpd=np.full(T, 0.02), palm=np.zeros((T, 3)), top_pos=obj[0, :3])
    r = lib.env_metrics(reset=np.zeros(T, bool), **common)
    assert r["lifted"] and r["started"] and r["start_step"] == 200 and r["contact"] and not r["early_contact"]
    assert r["contact_step"] == c and abs(r["contact_speed"] - 0.3) < 1e-9 and r["face_offset_xy"] < 1e-9
    a, b = c - 1, c + 6
    assert abs(r["J100"] - (-K * x[a:b + 1].sum() * dt - C * (x[b] - x[a]))) < 1e-12 and r["J100"] > 0
    assert not r["dropped"] and r["nail_depth"] is None if "nail_depth" in r else True
    # an episode reset before the contact: no strike counted, and the metrics stop at the reset
    reset = np.zeros(T, bool)
    reset[250] = True
    r2 = lib.env_metrics(reset=reset, **common)
    assert r2["episode_steps"] == 251 and r2["started"] and not r2["contact"]
    # contact before the top pose was reached counts as early contact
    succ_late = succ.copy()
    succ_late[200:] = 2
    succ_late[400:] = 5
    r3 = lib.env_metrics(reset=np.zeros(T, bool), **{**common, "succ": succ_late})
    assert r3["early_contact"] and not r3["contact"]
    # timed task: the strike starts when the phase is MOVE
    ph = np.zeros(T)
    ph[220:] = lib.MOVE
    r4 = lib.env_metrics(reset=np.zeros(T, bool), **{**common, "kind": "timed", "phase": ph})
    assert r4["start_step"] == 220 and r4["contact"]
    assert abs(r["speed_kept"] - 1.0) < 1e-9 and abs(r["momentum"] - 0.333 * 0.3) < 1e-9
    assert r["trace"]["x_from"] == -5 and len(r["trace"]["face_mm"]) == 50
    # a placed hammer: slowed from 0.3 to 0.03 m/s over the last 5 cm -> little of the approach speed kept
    fz2 = fz.copy()
    h = 0.075
    fz2[:c - 31] = P[2] + h
    for k in range(c - 31, c):
        h = max(h - (0.3 if h > 0.05 else 0.03 + 0.27 * h / 0.05) * dt, 1e-4)
        fz2[k] = P[2] + h
    obj2 = obj.copy()
    obj2[:, 2] = fz2 - face_l[2]
    rp = lib.env_metrics(reset=np.zeros(T, bool), **{**common, "obj": obj2})
    assert rp["contact"] and rp["speed_kept"] < 0.25, rp["speed_kept"]
    # impact / push split: an impact pulse on top of a 10 N push that starts at contact
    xs = np.zeros(T)
    xs[c:] = -10.0 / K
    xs[c:c + 20] += -0.004 * np.exp(-np.arange(20) / 1.5)
    rs = lib.env_metrics(reset=np.zeros(T, bool), **{**common, "x": xs})
    j_pulse = lib.gauge_impulse(np.where(np.arange(T) >= c, xs + 10.0 / K, 0.0), c - 1, c + 6, K, C)
    assert abs(rs["push_force"] - 10.0) < 0.2, rs["push_force"]
    assert abs(rs["impact_impulse"] - j_pulse) < 0.1 * j_pulse, (rs["impact_impulse"], j_pulse)
    print(f"    J100 {r['J100']:.4f}, peak {r['peak_force']:.2f} N, contact speed {r['contact_speed']:.3f} m/s, kept "
          f"{r['speed_kept']:.2f} (placed: {rp['speed_kept']:.2f}); split: impact {rs['impact_impulse']:.4f} "
          f"(pulse alone {j_pulse:.4f}), push {rs['push_force']:.2f} N")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
