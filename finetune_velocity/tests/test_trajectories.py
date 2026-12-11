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


def test_waypoint_times_and_reference_segment():
    # constant acceleration from rest, a = 2 m/s^2: s_k = 0.03 (k + 1), v_k = sqrt(2 a s_k), t_k = sqrt(2 s_k / a)
    a = 2.0
    s = 0.03 * (torch.arange(5, dtype=torch.float32) + 1.0)
    v = torch.zeros(5, 3)
    v[:, 0] = (2 * a * s) ** 0.5
    t = tg.waypoint_times(s.unsqueeze(0), v.unsqueeze(0), torch.tensor([5]))
    assert torch.allclose(t[0], (2 * s / a) ** 0.5, atol=1e-5), t
    # a block that ends at rest: the last segment's mean speed is v / 2; padding repeats the end time
    v2 = v.clone()
    v2[3] = 0.0
    t2 = tg.waypoint_times(s.unsqueeze(0), v2.unsqueeze(0), torch.tensor([4]))
    assert abs(t2[0, 3].item() - (t2[0, 2].item() + 0.03 / (0.5 * v2[2, 0].item()))) < 1e-5
    assert t2[0, 4].item() == t2[0, 3].item()
    times = t.expand(4, 5).clone()
    n_wp = torch.tensor([5, 5, 5, 5])
    tau = torch.tensor([0.0, 0.5 * t[0, 0].item(), 0.5 * (t[0, 1] + t[0, 2]).item(), 10.0])
    k, f, sdt = tg.reference_segment(times, n_wp, tau)
    assert k.tolist() == [0, 0, 2, 4]
    assert abs(sdt[0].item() - t[0, 0].item()) < 1e-6 and abs(sdt[2].item() - (t[0, 2] - t[0, 1]).item()) < 1e-6
    assert torch.allclose(f, torch.tensor([0.0, 0.5, 0.5, 1.0]), atol=1e-5), f


def test_interpolate_reference():
    # straight block along x from a start at rest; waypoints at 3, 6 cm with speeds 0.2, 0.3 m/s; the tool turns about z
    K = 3
    start_pos = torch.zeros(2, 3)
    start_head = torch.tensor([[0.1, 0.0, 0.0]]).expand(2, 3).clone()
    start_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(2, 4).clone()
    wp_pos = torch.zeros(2, K, 3)
    wp_pos[:, :, 0] = torch.tensor([0.03, 0.06, 0.09])
    wp_head = wp_pos.clone()
    wp_head[:, :, 0] += 0.1
    ang = torch.tensor([0.1, 0.2, 0.3])
    wp_quat = vg.quat_from_axis_angle_xyzw(torch.tensor([[0.0, 0.0, 1.0]]).expand(K, 3), ang).unsqueeze(0)
    wp_quat = wp_quat.expand(2, K, 4).clone()
    wp_vel = torch.zeros(2, K, 3)
    wp_vel[:, :, 0] = torch.tensor([0.2, 0.3, 0.0])
    wp_tan = torch.zeros(2, K, 3)
    wp_tan[:, :, 0] = 1.0
    k = torch.tensor([0, 1])
    f = torch.tensor([0.5, 0.25])
    # segment durations of constant acceleration: 0.03 m at mean 0.1 m/s = 0.3 s, at mean 0.25 m/s = 0.12 s
    sdt = torch.tensor([0.3, 0.12])
    r = tg.interpolate_reference(k, f, sdt, start_pos, start_quat, start_head, wp_pos, wp_quat, wp_head, wp_vel, wp_tan)
    # constant acceleration in a straight line: the Hermite head is exact: x = x0 + v0 t + (v1 - v0) t^2 / (2 dt)
    # (from rest, 0 -> 0.2 m/s over 0.3 s, at 0.15 s: 0.0075 m; 0.2 -> 0.3 m/s over 0.12 s, at 0.03 s: 0.006375 m)
    assert torch.allclose(r["head"][:, 0], torch.tensor([0.1075, 0.136375]), atol=1e-6), r["head"]
    assert torch.allclose(r["pos"][:, 0], torch.tensor([0.0075, 0.036375]), atol=1e-6), r["pos"]
    assert torch.allclose(r["vel"][:, 0], torch.tensor([0.1, 0.225]), atol=1e-6), r["vel"]
    assert torch.allclose(r["tan"], wp_tan[:, 0], atol=1e-6)
    ref_q = vg.quat_from_axis_angle_xyzw(torch.tensor([[0.0, 0.0, 1.0]]).expand(2, 3), torch.tensor([0.025, 0.12125]))
    assert torch.allclose(r["quat"], ref_q, atol=1e-5)


def test_time_indexed_reference_is_consistent():
    """On sampled blocks, the time-indexed reference moves at its own velocity: d(head)/dt matches the interpolated
    reference velocity, it ends at the end stop at the scheduled end, and it never exceeds the block's speed limit."""
    for level in (0.0, 1.0):
        g, pos, q, off, axis, sym = _inputs(n=400, seed=3)
        P = _params(level)
        out = tg.sample_motion_chunks(pos, q, off, axis, sym, VMIN, VMAX, P, generator=g)
        f = out["feasible"]
        m = int(f.sum())
        start_pos, start_quat = pos[f], out["set_quat"][f]
        start_head = start_pos + vg.quat_rotate_xyzw(start_quat, off[f])
        nw = out["n_wp"][f]
        times = tg.waypoint_times(out["wp_s"][f], out["wp_vel"][f], nw)
        rows = torch.arange(m)
        T = times[rows, nw - 1]
        dt = 1.0 / 60
        steps = int(float(T.max()) / dt) + 2
        heads, vels = [], []
        for i in range(steps):
            tau = torch.full((m,), i * dt)
            k, fr, sdt = tg.reference_segment(times, nw, tau)
            r = tg.interpolate_reference(k, fr, sdt, start_pos, start_quat, start_head, out["wp_pos"][f], out["wp_quat"][f],
                                         out["wp_head"][f], out["wp_vel"][f], out["wp_tan"][f])
            heads.append(r["head"])
            vels.append(r["vel"])
        H = torch.stack(heads, dim=1)
        V = torch.stack(vels, dim=1)
        fd = (H[:, 2:] - H[:, :-2]) / (2 * dt)
        t_grid = torch.arange(steps, dtype=torch.float32).unsqueeze(0) * dt
        inside = (t_grid[:, 1:-1] < T.unsqueeze(1) - dt) & (t_grid[:, 1:-1] > dt)
        err = (fd - V[:, 1:-1]).norm(dim=-1)[inside]
        speed = V[:, 1:-1].norm(dim=-1)[inside]
        rel = float(err.mean() / speed.mean())
        assert rel < 0.03, rel  # the head and its velocity come from the same Hermite curve
        end = out["wp_head"][f][rows, nw - 1]
        assert (H[:, -1] - end).norm(dim=-1).max() < 1e-5
        over = float(V.norm(dim=-1).max()) / P.v_max
        assert over <= 1.1, over  # the Hermite curve may exceed the waypoint speeds slightly between waypoints
        print(f"    level {level:.0f}: {m} blocks, duration mean {float(T.mean()):.2f} s max {float(T.max()):.2f} s, "
              f"|d(head)/dt - v_ref| / |v_ref| {rel:.3f}, max speed / v_max {over:.3f}")


def test_abrupt_ramps_are_steeper():
    """abrupt_frac: the shortest ramps that a_max allows give clearly larger accelerations along the schedule."""
    def max_decel(frac):
        g, pos, q, off, axis, sym = _inputs(n=600, seed=11)
        P = tg.TrajParams(v_max=0.4, bend_deg=0.0, rot_max_deg=0.0, n_seg_max=1, cone_deg=30.0, a_max=6.0,
                          ramp_down=(0.15, 0.4), abrupt_frac=frac, spacing=0.0075, k_max=192)
        out = tg.sample_motion_chunks(pos, q, off, axis, sym, VMIN, VMAX, P, generator=g)
        f = out["feasible"]
        nw = out["n_wp"][f]
        sp = out["wp_vel"][f].norm(dim=-1)
        t = tg.waypoint_times(out["wp_s"][f], out["wp_vel"][f], nw)
        dv = sp[:, 1:] - sp[:, :-1]
        dt = (t[:, 1:] - t[:, :-1]).clamp(min=1e-6)
        k = torch.arange(1, sp.shape[1]).unsqueeze(0)
        a = torch.where(k < nw.unsqueeze(1), -dv / dt, torch.zeros_like(dv))
        return float(a.max(dim=1).values.mean())
    gentle, abrupt = max_decel(0.0), max_decel(1.0)
    assert abrupt > gentle + 1.0, (gentle, abrupt)  # short blocks already ramp fast; abrupt adds > 1 m/s^2
    print(f"    mean max deceleration: ramps as drawn {gentle:.1f} m/s^2, shortest ramps {abrupt:.1f} m/s^2")


def test_draw_block_levels():
    """Per-block levels: on the 0.1 grid, within [0, L_max], spread over the whole range (devlog section 27)."""
    g = torch.Generator().manual_seed(0)
    lv = tg.draw_block_levels(20000, 0.73, "cpu", generator=g)
    assert float(lv.min()) == 0.0 and float(lv.max()) <= 0.73 + 1e-6
    on_grid = (lv * 10 - torch.round(lv * 10)).abs() < 1e-4
    assert bool((on_grid | (lv == 0.73)).all())
    assert abs(float(lv.mean()) - 0.73 / 2) < 0.03, float(lv.mean())
    assert len(torch.unique(lv)) <= 9  # 0.0 .. 0.7 (and 0.73): few sampler calls per reset batch
    assert bool((tg.draw_block_levels(100, 0.0, "cpu") == 0).all())  # L_max 0: every block at level 0 (as v4)


def test_scheduled_curriculum():
    """L_max rises linearly over ramp_steps, holds while the lost rate or static success is out of bounds."""
    S = vg.ScheduledCurriculum
    s = S(ramp_steps=1000, check_every=160)
    ups = []
    for step in range(16, 2001, 16):  # one stats window = 16 control steps
        s.add(lost=1, started=20, static_success=9, static_total=10)
        d = s.update(step)
        if d == "up":
            ups.append((step, round(s.level, 3)))
    assert ups[0] == (160, 0.16) and ups[-1][1] == 1.0 and ups[-1][0] == 1120
    s = S(ramp_steps=1000, check_every=160)
    s.add(10, 20, 9, 10)
    assert s.update(160) == "brake" and s.level == 0.0 and s.braked == 1  # lost rate 0.5 > 0.25
    s.add(1, 20, 9, 10)
    assert s.update(320) == "up" and abs(s.level - 0.16) < 1e-9  # a held period does not count
    s.add(0, 20, 2, 10)
    assert s.update(480) == "brake"  # static success 0.2 < 0.5
    f = S(ramp_steps=1000, level=1.0, fixed=True)
    f.add(0, 1, 1, 1)
    assert f.update(10**6) is None and f.level == 1.0
    t = S(ramp_steps=1000, level=0.5)
    t.add(0, 10, 1, 1)
    t.update(500)
    assert abs(t.level - 0.75) < 1e-9


def test_phase_window():
    """Phase weighting: transient steps, then settle_steps settle steps; nothing before the first transient of a block;
    hold steps neither count nor advance the window; the sign of the last phase is kept."""
    a = [0.0, 0.5, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0]
    mv = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
    since = torch.full((1,), 1 << 20, dtype=torch.long)
    last = torch.zeros(1, dtype=torch.long)
    tr, st, ls = [], [], []
    for ai, mi in zip(a, mv):
        t_, s_, since, last = tg.phase_window(torch.tensor([ai]), torch.tensor([bool(mi)]), since, last, 1.0, 2)
        tr.append(int(bool(t_[0])))
        st.append(int(bool(s_[0])))
        ls.append(int(last[0]))
    assert tr == [0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0], tr
    assert st == [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0], st  # step 5 holds: not counted, window continues after it
    assert ls == [0, 0, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1], ls


def test_velocity_window_centre():
    """windowed_velocity over constant acceleration equals the velocity velocity_window_centre steps back, for the full
    window and the shortened one after a reset; the legacy centre is off by a dt / 2."""
    dt, acc, v0, W = 1 / 60, -6.0, 0.4, 3
    hist = torch.zeros(1, W + 2, 3)
    hist_n = torch.zeros(1, dtype=torch.long)
    for k in range(8):
        t = k * dt
        p = torch.tensor([[v0 * t + 0.5 * acc * t * t, 0.0, 0.0]])
        hist, hist_n = tg.push_head_history(hist, hist_n, p)
        v = tg.windowed_velocity(hist, hist_n, W, dt, torch.tensor([[v0 + acc * t, 0.0, 0.0]]))
        c = tg.velocity_window_centre(hist_n, W)
        assert abs(float(v[0, 0]) - (v0 + acc * (t - float(c[0]) * dt))) < 1e-5, (k, float(v[0, 0]), float(c[0]))
        if k >= W:
            cl = tg.velocity_window_centre(hist_n, W, legacy=True)
            err = abs(float(v[0, 0]) - (v0 + acc * (t - float(cl[0]) * dt)))
            assert abs(err - abs(acc) * dt / 2) < 1e-5, err


def test_tracking_kernel():
    """wide share 0 is the narrow kernel; 0.5 mixes. At v4.1's level-1 errors the mixed kernel's slope is larger: a
    little for the position (2.7 cm against sigmaPos 0.01, wide 0.05: x 1.4), much for the decelerating velocity error
    (0.14 m/s against 0.15 x 0.15 m/s, wide 0.5 x 0.15: x 12)."""
    h = 1e-4
    for err, scale, wide, lo, hi in ((0.027, 0.01, 0.05, 1.2, 2.0), (0.14 / 0.15, 0.15, 0.5, 8.0, 30.0)):
        e = torch.tensor([0.0, err])
        s = torch.tensor([scale, scale])
        q0, n0 = tg.tracking_kernel(e, s, wide, 0.0)
        assert torch.allclose(q0, torch.exp(-e / s)) and torch.allclose(q0, n0)
        q, n = tg.tracking_kernel(e, s, wide, 0.5)
        assert torch.allclose(n, n0) and abs(float(q[0]) - 1.0) < 1e-6
        assert torch.allclose(q, 0.5 * n0 + 0.5 * torch.exp(-e / wide))
        slope_n = (tg.tracking_kernel(e + h, s, wide, 0.0)[0] - q0) / h
        slope_m = (tg.tracking_kernel(e + h, s, wide, 0.5)[0] - q) / h
        ratio = abs(float(slope_m[1]) / float(slope_n[1]))
        assert lo < ratio < hi, (err, ratio)


def _v42_params(level, **kw):
    """Sampler settings of trajectory.yaml + trajectory_v42.yaml at a level (devlog section 31)."""
    def lerp(a, b):
        return a + (b - a) * level
    d = dict(v_max=lerp(0.3, 0.4), bend_deg=lerp(0.0, 90.0), rot_max_deg=lerp(0.0, 150.0),
             n_seg_max=int(round(lerp(1, 6))), cone_deg=lerp(30.0, 180.0), p_arc=lerp(0.0, 0.4),
             arc_max_deg=lerp(0.0, 180.0), a_max=lerp(3.0, 6.0), abrupt_frac=lerp(0.0, 0.5),
             ramp_up=(lerp(0.15, 0.05), 0.6), ramp_down=(lerp(0.15, 0.05), 0.4), spacing=0.0075, k_max=192,
             down_frac=0.5, tries=16, change_prob=lerp(0.5, 0.75), change_max=int(round(lerp(2, 4))),
             near_stop_frac=lerp(0.15, 0.35))
    d.update(kw)
    return tg.TrajParams(**d)


def _schedule(out, f):
    """Waypoint speeds, times, arc lengths and counts of the feasible blocks."""
    nw = out["n_wp"][f]
    sp = out["wp_vel"][f].norm(dim=-1)
    S = out["wp_s"][f]
    t = tg.waypoint_times(S, out["wp_vel"][f], nw)
    return sp, t, S, nw


def test_speed_change_profile():
    """speed_change_profile on a straight stretch: g = 1 before the first event, in (0, 1], every transition within
    a_max (|d(v^2)/ds| <= 2 a_max), dips reach the near-stop speed, events only where there is room."""
    m = 3000
    g = torch.Generator().manual_seed(5)
    s = torch.linspace(0.0, 0.8, 1601).unsqueeze(0).expand(m, 1601).clone()
    start = torch.full((m,), 0.1)
    end = 0.1 + 0.6 * torch.rand(m, generator=g)
    peak = 0.2 + 0.2 * torch.rand(m, generator=g)
    for a_max, abrupt in ((3.0, 0.0), (6.0, 1.0)):
        P = tg.TrajParams(v_max=0.4, bend_deg=0, rot_max_deg=0, n_seg_max=1, cone_deg=30, a_max=a_max,
                          abrupt_frac=abrupt, change_prob=1.0, change_max=3, near_stop_frac=0.5)
        gs, n_ev = tg.speed_change_profile(s, start, end, peak, P, generator=g)
        assert float(gs.min()) > 0.0 and float(gs.max()) <= 1.0 + 1e-6
        before = s < start.unsqueeze(1)
        assert bool(((gs - 1.0).abs() < 1e-6)[before].all())
        after = s > end.unsqueeze(1)
        assert bool(((gs - gs[:, -1:]).abs() < 1e-5)[after].all())  # constant after the last event
        v = gs * peak.unsqueeze(1)
        dv2 = (v[:, 1:] ** 2 - v[:, :-1] ** 2).abs()
        ds = s[:, 1:] - s[:, :-1]
        assert bool((dv2 <= 2 * a_max * ds * 1.02 + 1e-6).all()), float((dv2 / (2 * ds)).max())
        room = torch.floor((end - start) / P.change_min_part).long()
        assert bool((n_ev <= torch.minimum(room, torch.full_like(room, 3))).all()) and float((n_ev > 0).float().mean()) > 0.9
        near_stop = (v.min(dim=1).values < 0.0801) & (n_ev > 0)
        assert float(near_stop.float().mean()) > 0.2, float(near_stop.float().mean())
        changed = ((gs - 1.0).abs() > 1e-3).any(dim=1)
        assert bool((changed <= (n_ev > 0)).all())
        print(f"    a_max {a_max:.0f} abrupt {abrupt:.0f}: events/stretch {float(n_ev.float().mean()):.2f}, blocks with a "
              f"near stop {float(near_stop.float().mean()):.2f}, max d(v^2)/(2 ds) {float((dv2 / (2 * ds)).max()):.2f}")


def test_speed_changes_in_blocks():
    """v4.2 blocks: still within v_max and a_max between waypoints, at rest at the end, feasible as often as before;
    a good share has events, some with near stops; the schedule (waypoint_times) has more accelerating /
    decelerating time, and at level 0 off (change_prob 0) the sampler is v4.1's."""
    for level in (0.0, 1.0):
        g, pos, q, off, axis, sym = _inputs(n=1500, seed=21)
        P = _v42_params(level)
        out = tg.sample_motion_chunks(pos, q, off, axis, sym, VMIN, VMAX, P, generator=g)
        f = out["feasible"]
        g0, pos0, q0, off0, axis0, sym0 = _inputs(n=1500, seed=21)
        P0 = _v42_params(level, change_prob=0.0)
        out0 = tg.sample_motion_chunks(pos0, q0, off0, axis0, sym0, VMIN, VMAX, P0, generator=g0)
        f0 = out0["feasible"]
        assert float(f.float().mean()) > float(f0.float().mean()) - 0.05, (f.float().mean(), f0.float().mean())
        sp, t, S, nw = _schedule(out, f)
        m = sp.shape[0]
        rows = torch.arange(m)
        assert float(sp.max()) <= P.v_max + 1e-4 and float(sp[rows, nw - 1].max()) < 1e-6
        dv2 = (sp[:, 1:] ** 2 - sp[:, :-1] ** 2).abs()
        ds = S[:, 1:] - S[:, :-1]
        assert bool((dv2 <= 2 * P.a_max * ds * 1.05 + 1e-4).all()), float((dv2 - 2 * P.a_max * ds).max())
        assert bool((t[:, 1:] >= t[:, :-1] - 1e-9).all()) and bool(torch.isfinite(t).all())
        T = t[rows, nw - 1]
        nc = out["n_changes"][f]
        has = float((nc > 0).float().mean())
        assert has > 0.5 * P.change_prob, has
        # stop and go: a waypoint below 0.085 m/s with one faster than 0.15 m/s before it and one after it
        k = torch.arange(sp.shape[1]).unsqueeze(0)
        valid = k < nw.unsqueeze(1)
        fast = (sp > 0.15) & valid
        big = sp.shape[1] + 1
        first_fast = torch.where(fast.any(1), fast.float().argmax(1), torch.full((m,), big))
        last_fast = torch.where(fast.any(1), (k * fast.long()).max(1).values, torch.full((m,), -1))
        dip = (sp < 0.085) & valid & (k > first_fast.unsqueeze(1)) & (k < last_fast.unsqueeze(1))
        frac_dip = float(dip.any(1).float().mean())

        def transient_share(sp_, t_, nw_):
            dv = sp_[:, 1:] - sp_[:, :-1]
            dt = (t_[:, 1:] - t_[:, :-1]).clamp(min=1e-6)
            a = dv / dt
            kk = torch.arange(1, sp_.shape[1]).unsqueeze(0)
            ok = kk < nw_.unsqueeze(1)
            return float((dt * ((a.abs() > 1.0) & ok).float()).sum() / (dt * ok.float()).sum())
        sp0, t0, S0, nw0 = _schedule(out0, f0)
        sh, sh0 = transient_share(sp, t, nw), transient_share(sp0, t0, nw0)
        ev = nc > 0
        sh_ev, sh_none = transient_share(sp[ev], t[ev], nw[ev]), transient_share(sp[~ev], t[~ev], nw[~ev])
        assert sh_ev > sh_none + 0.01, (sh_ev, sh_none)
        assert float(T.max()) < 40.0, float(T.max())
        if level == 1.0:
            assert frac_dip > 0.15, frac_dip
        print(f"    level {level:.0f}: feasible {float(f.float().mean()):.2f} (without changes "
              f"{float(f0.float().mean()):.2f}), blocks with events {has:.2f} ({float(nc.float().mean()):.2f} per block), "
              f"stop-and-go {frac_dip:.2f}, time with |a| > 1 m/s^2 {sh:.3f} (blocks with events {sh_ev:.3f}, without "
              f"{sh_none:.3f}; sampler without changes {sh0:.3f}), duration mean "
              f"{float(T.mean()):.1f} s max {float(T.max()):.1f} s (without: mean {float(t0[torch.arange(len(nw0)), nw0 - 1].mean()):.1f} s)")


if __name__ == "__main__":
    tests = [v for k_, v in sorted(globals().items()) if k_.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
