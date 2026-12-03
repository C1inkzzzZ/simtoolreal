"""Tests of the strike reference traces (finetune_velocity/force_eval/strike.py). numpy only:
    python finetune_velocity/tests/test_strike.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "force_eval"))
import strike as st  # noqa: E402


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
            assert abs(np.linalg.norm(fv[h]) - v) < 1e-6  # at v* at contact
            assert np.allclose(tr["head_vel"][h], fv[h], atol=1e-6)  # no rotation in the run-in: head moves as the face
            acc = np.gradient(fv, tr["dt"], axis=0)
            assert np.linalg.norm(acc, axis=1).max() <= 3.0 * 1.6 + 1e-6  # finite differences at the ramp corners
            run_in = (tr["face"][:, 2] > P[2]) & (tr["face"][:, 2] < P[2] + 0.06 - 1e-9)
            tilts = [np.degrees(np.arccos(np.clip(abs((st.matrix_from_quat(q) @ [0, -1, 0])[2]), -1, 1)))
                     for q in tr["obj_quat"][run_in]]
            assert max(tilts) < 1e-3, max(tilts)  # no tilt in the run-in
            top_tilt = np.degrees(np.arccos(abs((st.matrix_from_quat(tr["obj_quat"][0]) @ [0, -1, 0])[2])))
            assert abs(top_tilt - 25) < 1e-6
            assert tr["face"][-1][2] < P[2] - 0.02 + 1e-9  # goes through by `follow`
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
    gap = np.linalg.norm(np.diff(g0[:, :3], axis=0), axis=1)
    print(f"    {len(g0)} pose goals, object moves {np.round(gap, 3)} m between them")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
