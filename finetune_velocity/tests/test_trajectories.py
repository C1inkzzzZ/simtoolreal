"""CPU tests for the trajectory-goal sampler (no Isaac Gym, no GPU).

  python finetune_velocity/tests/test_trajectories.py
"""

import importlib.util
import math
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Register under the package names so trajectory_goals' imports resolve without importing isaacgymenvs.
vg = load("isaacgymenvs.tasks.simtoolreal.velocity_goals", "isaacgymenvs/tasks/simtoolreal/velocity_goals.py")
tg = load("isaacgymenvs.tasks.simtoolreal.trajectory_goals", "isaacgymenvs/tasks/simtoolreal/trajectory_goals.py")

VMIN = torch.tensor([-0.35, -0.2, 0.6])
VMAX = torch.tensor([0.35, 0.2, 0.95])


def _inputs(n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = VMIN + (VMAX - VMIN) * torch.rand(n, 3, generator=g)
    q = torch.randn(n, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    off = torch.zeros(n, 3)
    off[:, 0] = 0.12
    axis = torch.zeros(n, 3)
    axis[:, 1] = 1.0
    sym = torch.zeros(n, dtype=torch.bool)
    sym[: n // 2] = True
    return g, pos, q, off, axis, sym


def _params(level):
    def lerp(a, b):
        return a + (b - a) * level

    return tg.TrajParams(v_max=lerp(0.35, 0.6), bend_deg=lerp(0.0, 90.0), rot_max_deg=lerp(0.0, 150.0),
                         n_seg_max=int(round(lerp(1, 6))), cone_deg=lerp(30.0, 180.0),
                         p_arc=lerp(0.0, 0.4), arc_max_deg=lerp(0.0, 180.0))


def _check(level):
    g, pos, q, off, axis, sym = _inputs()
    P = _params(level)
    out = tg.sample_motion_chunks(pos, q, off, axis, sym, VMIN, VMAX, P, generator=g)
    f = out["feasible"]
    assert f.float().mean() > 0.6, f.float().mean()  # level 1 about 0.77
    nw = out["n_wp"][f]
    H, V, Q, S, Pp = out["wp_head"][f], out["wp_vel"][f], out["wp_quat"][f], out["wp_s"][f], out["wp_pos"][f]
    m, K = V.shape[0], V.shape[1]
    rows = torch.arange(m)
    k = torch.arange(K).unsqueeze(0)
    valid = k < nw.unsqueeze(1)
    speed = V.norm(dim=-1)

    # speed limits, rest at the end, acceleration limit between waypoints and from the set pose
    assert speed.max() <= P.v_max + 1e-4
    assert speed[rows, nw - 1].max() < 1e-6
    assert (speed[:, 0] ** 2 <= 2 * P.a_max * S[:, 0] + 1e-4).all()
    dv2 = (speed[:, 1:] ** 2 - speed[:, :-1] ** 2).abs()
    ds = S[:, 1:] - S[:, :-1]
    assert (dv2 <= 2 * P.a_max * ds * 1.05 + 1e-4).all(), (dv2 - 2 * P.a_max * ds).max()

    # waypoints about `spacing` apart along the path (never a sliver)
    step = (H[:, 1:] - H[:, :-1]).norm(dim=-1)
    vstep = valid[:, 1:]
    assert step[vstep].max() <= P.spacing * 1.6 + 1e-4, step[vstep].max()  # chords of a curved path
    assert step[vstep].min() >= P.spacing * 0.5, step[vstep].min()

    # goal velocity points along the path (central difference) at interior moving waypoints
    fwd = H[:, 2:] - H[:, :-2]
    cos = (fwd * V[:, 1:-1]).sum(-1) / (fwd.norm(dim=-1) * V[:, 1:-1].norm(dim=-1)).clamp(min=1e-9)
    interior = valid[:, 2:] & (speed[:, 1:-1] > 1e-3)
    # central-difference chord over two 3 cm steps vs the exact tangent: tight bends allow ~35-45° between them
    # (the chord, not the tangent, is what we can measure from waypoints: on 8 cm radius arcs it differs by ~20-40°)
    assert (cos[interior] > 0.8).float().mean() > 0.98, (cos[interior] > 0.8).float().mean()
    assert cos[interior].mean() > 0.97, cos[interior].mean()

    # poses: unit quaternions, head = tool origin + R r_head
    assert ((Q.norm(dim=-1) - 1).abs() < 1e-4).all()
    r = off[:1].expand(m, 3).unsqueeze(1).expand(m, K, 3)
    assert ((Pp + vg.quat_rotate_xyzw(Q, r) - H).abs() < 1e-4).all()

    # feasibility: moving waypoints within the margin, end stop inside, head above the table
    mg = P.volume_margin
    assert ((Pp >= VMIN - mg - 1e-5) & (Pp <= VMAX + mg + 1e-5)).all()
    end = Pp[rows, nw - 1]
    assert ((end >= VMIN - 1e-5) & (end <= VMAX + 1e-5)).all()
    assert (H[..., 2] >= P.min_head_z - 1e-5).all()
    return out, f, P


def test_level0_straight_slow():
    out, f, P = _check(0.0)
    H, nw = out["wp_head"][f], out["n_wp"][f]
    Q = out["wp_quat"][f]
    # straight line: every waypoint on the line from the first to the end stop; no rotation along the chunk
    rows = torch.arange(H.shape[0])
    d = H[rows, nw - 1] - H[:, 0]
    d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    rel = H - H[:, :1]
    perp = (rel - (rel * d.unsqueeze(1)).sum(-1, keepdim=True) * d.unsqueeze(1)).norm(dim=-1)
    assert perp.max() < 1e-3, perp.max()
    dq = (Q * Q[:, :1]).sum(-1).abs()
    assert (dq > 1 - 1e-5).all()
    print(f"    level 0: feasible {f.float().mean():.2f}, waypoints {nw.float().mean():.1f}")


def test_level1_curved_fast():
    out, f, P = _check(1.0)
    nw = out["n_wp"][f]
    assert nw.max() > 12  # multi-segment chunks happen
    assert (out["n_arc"][f] > 0).float().mean() > 0.2  # arc (rotation-dominated) segments happen
    peak = out["wp_vel"][f].norm(dim=-1).max(dim=1).values
    print(f"    level 1: feasible {f.float().mean():.2f}, waypoints {nw.float().mean():.1f}, "
          f"mean peak speed {peak.mean():.2f} m/s, down {out['is_down'][f].float().mean():.2f}")


def test_slerp():
    a = vg.quat_from_axis_angle_xyzw(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([0.0]))
    b = vg.quat_from_axis_angle_xyzw(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([math.pi / 2]))
    mid = tg.quat_slerp_xyzw(a, b, torch.tensor([0.5]))
    ref = vg.quat_from_axis_angle_xyzw(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([math.pi / 4]))
    assert ((mid - ref).abs() < 1e-5).all()


def test_waypoint_pass():
    P = tg.PassParams(eps_kp=0.02, sigma_pos=0.02, sigma_v=0.5, eps_v=0.5, reach_dist=0.015)
    wp_head = torch.zeros(5, 3)
    wp_tan = torch.tensor([[1.0, 0.0, 0.0]]).expand(5, 3).clone()
    wp_vel = 0.4 * wp_tan
    #             reached, matching   / not reached, behind / crossed laterally / far away / reached, too slow
    head = torch.tensor([[-0.005, 0, 0], [-0.05, 0.0, 0], [0.002, 0.05, 0], [-0.2, 0.05, 0], [-0.01, 0, 0]])
    vel = torch.tensor([[0.4, 0, 0], [0.4, 0, 0], [0.3, 0.2, 0], [0.4, 0, 0], [0.1, 0, 0]])
    kp = torch.tensor([0.01, 0.06, 0.06, 0.2, 0.012])
    out = tg.waypoint_pass(kp, head, vel, wp_head, wp_tan, wp_vel, P)
    assert out["passed"].tolist() == [True, False, True, False, True]
    assert out["reached"].tolist() == [True, False, False, False, True]  # 0.010 and 0.012 <= reach_dist 0.015
    assert out["crossed"].tolist() == [False, False, True, False, False]
    assert out["abandon"].tolist() == [False, False, False, True, False]
    assert out["success"].tolist() == [True, False, False, False, False]  # last: |dv| 0.3 > 0.5 * 0.4
    assert abs(out["q_v"][0].item() - 1.0) < 1e-6
    assert abs(out["lateral"][2].item() - 0.05) < 1e-6
    assert abs(out["v_perp_rel"][2].item() - 0.5) < 1e-6
    # far but within eps_kp: no advance by reaching (only crossing would), yet a pass there would count as success
    far = tg.waypoint_pass(torch.tensor([0.018]), head[:1], vel[:1], wp_head[:1], wp_tan[:1], wp_vel[:1], P)
    assert not far["reached"].item() and far["success"].item()
    # slow waypoint: the velocity reference is floored at v_floor
    out2 = tg.waypoint_pass(kp[:1], head[:1], torch.zeros(1, 3), wp_head[:1], wp_tan[:1], 0.01 * wp_tan[:1], P)
    assert abs(out2["dv_rel"][0].item() - 0.01 / 0.1) < 1e-5


def test_windowed_velocity():
    dt = 1.0 / 60
    n, H = 3, 6
    hist = torch.zeros(n, H, 3)
    hist_n = torch.zeros(n, dtype=torch.long)
    fallback = torch.full((n, 3), 7.0)
    # straight motion at 0.3 m/s along x with +-1 mm jitter in y every other step
    for t in range(8):
        jit = 0.001 if t % 2 else -0.001
        pos = torch.tensor([[0.3 * t * dt, jit, 0.0]]).expand(n, 3).clone()
        hist, hist_n = tg.push_head_history(hist, hist_n, pos)
    assert hist_n.tolist() == [H] * n
    v1 = tg.windowed_velocity(hist, hist_n, 1, dt, fallback)
    v3 = tg.windowed_velocity(hist, hist_n, 3, dt, fallback)
    v4 = tg.windowed_velocity(hist, hist_n, 4, dt, fallback)
    assert abs(v1[0, 0].item() - 0.3) < 1e-5 and abs(v3[0, 0].item() - 0.3) < 1e-5
    assert abs(abs(v1[0, 1].item()) - 0.12) < 1e-5  # 2 mm per step -> 0.12 m/s sideways, 40% of the speed
    assert abs(abs(v3[0, 1].item()) - 0.04) < 1e-5  # the same jitter over 3 steps: a third
    assert abs(v4[0, 1].item()) < 1e-6  # an even window cancels this alternating jitter
    # after a reset: no history -> fallback; then the window grows with the steps available
    hist_n[1] = 0
    hist_n[2] = 2
    v = tg.windowed_velocity(hist, hist_n, 3, dt, fallback)
    assert (v[1] == 7.0).all()
    assert abs(v[2, 0].item() - 0.3) < 1e-5 and abs(v[2, 1].item() - v1[2, 1].item()) < 1e-6  # one-step window


def test_preview_indices():
    nxt = torch.tensor([1, 5, 9, 0])
    n_wp = torch.tensor([20, 10, 10, 4])
    idx = tg.preview_indices(nxt, n_wp, [3, 7])
    assert idx.tolist() == [[3, 7], [7, 9], [9, 9], [2, 3]]


def test_regression_stats():
    xs = [0.2, 0.25, 0.3, 0.35]
    def sums(ys):
        return (len(xs), sum(xs), sum(ys), sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys)),
                sum(y * y for y in ys))
    slope, corr = tg.regression_stats(*sums([0.9 * x + 0.02 for x in xs]))  # follows the command
    assert abs(slope - 0.9) < 1e-9 and abs(corr - 1.0) < 1e-9
    slope, corr = tg.regression_stats(*sums([0.28, 0.27, 0.28, 0.27]))  # its own pace, whatever the command
    assert abs(slope) < 0.1
    assert math.isnan(tg.regression_stats(*sums(xs)[:1], 0.6, 0.6, 0.09, 0.09, 0.09)[0])  # one sample


def test_waypoint_angular_velocity():
    K = 6
    theta = 0.1 * torch.arange(K, dtype=torch.float32)
    axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(K, 3)
    q = vg.quat_from_axis_angle_xyzw(axis, theta).unsqueeze(0)  # (1, K, 4): 0.1 rad about z per waypoint
    s = (0.03 * torch.arange(K, dtype=torch.float32)).unsqueeze(0)
    v = torch.tensor([[0.3, 0.0, 0.0]]).expand(K, 3).unsqueeze(0).clone()  # 0.03 m at 0.3 m/s: 0.1 s per segment
    w = tg.waypoint_angular_velocity(q, v, s, torch.tensor([5]))
    assert torch.allclose(w[0, :5, 2], torch.ones(5), atol=1e-4), w[0, :, 2]  # 1 rad/s about +z
    assert w[0, :5, :2].abs().max() < 1e-5
    assert (w[0, 5] == 0).all()  # past the end stop
    w_rev = tg.waypoint_angular_velocity(vg.quat_from_axis_angle_xyzw(axis, -theta).unsqueeze(0), v, s, torch.tensor([6]))
    assert torch.allclose(w_rev[0, :, 2], -torch.ones(6), atol=1e-4)  # turning the other way


def test_sliding_goal_fraction():
    wp = torch.tensor([[0.03, 0.0, 0.0]]).expand(4, 3)
    prev = torch.zeros(4, 3)
    tan = torch.tensor([[1.0, 0.0, 0.0]]).expand(4, 3)
    head = torch.tensor([[-0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.015, 0.0, 0.0], [0.04, 0.0, 0.0]])
    f = tg.sliding_goal_fraction(head, wp, prev, tan)
    assert torch.allclose(f, torch.tensor([0.0, 0.0, 0.5, 1.0]), atol=1e-6), f  # before, at prev (offset), mid, past


if __name__ == "__main__":
    tests = [v for k_, v in sorted(globals().items()) if k_.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
