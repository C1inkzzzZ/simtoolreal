"""Smooth random trajectory goals for velocity-conditioned fine-tuning (pure torch, no Isaac Gym; CPU-testable).

A *motion chunk* replaces v1/v2's "lead-in + strike":

    set pose (static goal, official hold rule)
      -> waypoints along a smooth head path, each with a pose and a head velocity (passed through, no hold)
      -> end stop (static goal, official hold rule)

The path is defined for the **head center** and built from 1..n_seg_max segments joined with continuous tangents:
  * bend segments: cubic Bezier curves (curvature set by bend_deg), orientation slerped toward a random rotation;
  * arc segments: the tool turns rigidly about a pivot behind the head (by default on the handle line, like a wrist),
    so the head sweeps a circular arc and the motion is rotation-dominated (hammer swings, flips).
The speed along the path is a smooth window (quintic smoothstep ramps from rest and back to rest, asymmetric, a
plateau in between), capped by an acceleration limit. Every waypoint's goal velocity is the path tangent times the
speed there, so consecutive goals are dynamically consistent by construction (the v1/v2 diagnosis: the policy reached
the lead-in moving backwards and sideways because the goal sequence was not).

Geometry ranges are set so that DexToolBench's task trajectories are covered with room to spare (DexToolBench is a
coverage floor, not the target; finetune_velocity/docs/devlog.md section 14).
Conventions as in the env: quaternions xyzw, tool frame origin at the handle center with +x toward the head.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

from isaacgymenvs.tasks.simtoolreal.velocity_goals import (
    any_perpendicular,
    cone_sample,
    quat_from_axis_angle_xyzw,
    quat_mul_xyzw,
    quat_rotate_xyzw,
)

_SMOOTHSTEP_SSP_MAX = 1.1948  # max over [0, 1] of S(x) S'(x) for S = 6x^5 - 15x^4 + 10x^3


@dataclass
class TrajParams:
    v_max: float  # m/s, peak head speed of a chunk is drawn in [peak_frac * v_max, v_max]
    bend_deg: float  # bend segments: max angle between start tangent and chord, and between chord and end tangent
    rot_max_deg: float  # bend segments: max orientation change per segment
    n_seg_max: int  # segments per chunk drawn uniformly from 1..n_seg_max
    cone_deg: float  # start direction within this angle of the head's face axis (as in v1/v2)
    p_arc: float = 0.0  # probability that a segment is an arc (rigid rotation about a pivot)
    arc_max_deg: float = 0.0  # arc segments: max swept angle
    arc_radius: Tuple[float, float] = (0.08, 0.30)  # m, pivot-to-head distance of arc segments
    arc_pivot_on_handle: float = 0.7  # probability that the arc pivot lies on the handle line (wrist-like swing)
    seg_len: Tuple[float, float] = (0.06, 0.30)  # m, chord (bend) or arc length of each segment
    peak_frac: Tuple[float, float] = (0.5, 1.0)
    ramp_up: Tuple[float, float] = (0.15, 0.6)  # fraction of the chunk's path used to speed up from rest
    ramp_down: Tuple[float, float] = (0.15, 0.4)  # fraction used to slow down to rest (short = strike-like)
    a_max: float = 3.0  # m/s^2 along the path
    # share of blocks whose speed-up / slow-down ramp (each drawn separately) is the shortest that a_max allows:
    # abrupt starts and strike-like stops (devlog section 24). Note: the waypoints are `spacing` apart, so the realised
    # acceleration is also capped at about v^2 / (2 spacing)
    abrupt_frac: float = 0.0
    # speed changes inside the motion (v4.2, devlog section 31): a share change_prob of blocks gets 1..change_max
    # events between the speed-up and the slow-down ramp, each in its own equal part of that stretch. An event is a
    # change to a new plateau speed (alternately slow, [change_low, 0.55] x peak, and fast, [0.75, 1] x peak), or
    # (share near_stop_frac) a dip: down to a near-stop speed (near_stop_speed, m/s), on for near_stop_dwell m, then up
    # to a new plateau. Every transition is a quintic smoothstep at most as steep as a_max allows; with probability
    # abrupt_frac exactly that steep, otherwise up to change_stretch[1] times longer. Off by default.
    change_prob: float = 0.0
    change_max: int = 0
    change_low: float = 0.3
    near_stop_frac: float = 0.0
    near_stop_speed: Tuple[float, float] = (0.03, 0.08)
    near_stop_dwell: Tuple[float, float] = (0.0, 0.02)
    change_min_part: float = 0.03  # m, an event needs at least this much path; fewer events on shorter stretches
    # transitions that are not abrupt are this many times longer than the shortest (peak acceleration a_max / stretch,
    # so that most changes still accelerate faster than the 1 m/s^2 the phase weighting and statistics look at)
    change_stretch: Tuple[float, float] = (1.0, 2.5)
    change_ramp_scale: float = 0.6  # blocks with events draw their start / end ramps this much shorter (more room)
    spacing: float = 0.03  # m of arc length between waypoints (widened if the chunk would exceed k_max waypoints)
    k_max: int = 48  # waypoints per chunk (the last one is the end stop)
    down_frac: float = 0.25
    down_max_z: float = -0.85
    volume_margin: float = 0.10  # m the moving waypoints may leave the target volume; the end stop must stay inside
    min_head_z: float = 0.58  # head center of every waypoint above this (table top ~0.53)
    tries: int = 8
    fine: int = 24  # samples per segment for the arc-length parametrisation


def quat_slerp_xyzw(q0: Tensor, q1: Tensor, t: Tensor) -> Tensor:
    """Slerp between unit quaternions (..., 4) at t (...,) in [0, 1] (shortest path)."""
    dot = (q0 * q1).sum(-1)
    q1 = torch.where((dot < 0).unsqueeze(-1), -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_t = torch.sin(theta)
    small = sin_t < 1e-4
    w0 = torch.where(small, 1.0 - t, torch.sin((1.0 - t) * theta) / sin_t.clamp(min=1e-4))
    w1 = torch.where(small, t, torch.sin(t * theta) / sin_t.clamp(min=1e-4))
    q = w0.unsqueeze(-1) * q0 + w1.unsqueeze(-1) * q1
    return q / q.norm(dim=-1, keepdim=True)


def random_rotation_xyzw(m: int, max_deg: float, device, generator: Optional[torch.Generator] = None) -> Tensor:
    """Rotations about uniformly random axes by angles uniform in [0, max_deg]."""
    axis = torch.randn(m, 3, device=device, generator=generator)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    ang = torch.rand(m, device=device, generator=generator) * math.radians(max_deg)
    return quat_from_axis_angle_xyzw(axis, ang)


def smoothstep(x: Tensor) -> Tensor:
    x = x.clamp(0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _uniform(lo_hi, m, dev, generator):
    return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(m, device=dev, generator=generator)


def _unit(v: Tensor) -> Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-9)


_SMOOTHSTEP_DMAX = 1.875  # max over [0, 1] of S'(x)


def _transition_length(v_hi: Tensor, dv: Tensor, a_max: float) -> Tensor:
    """Shortest path length (m) of a smoothstep speed change by dv whose speed stays <= v_hi, at acceleration <= a_max:
    a = v dv/ds <= v_hi |dv| S'max / L."""
    return _SMOOTHSTEP_DMAX * v_hi * dv.abs() / a_max


def speed_change_profile(s: Tensor, start: Tensor, end: Tensor, peak: Tensor, params: TrajParams,
                         generator: Optional[torch.Generator] = None):
    """Speed factor g(s) in (0, 1] (m, K) for the stretch [start, end] (m,) of each block between its ramps, and the
    number of events (m,). g = 1 before the first event; each event adds smoothstep transitions inside its own part of
    the stretch, so the acceleration bound of every transition holds where the ramps' window is 1. Transitions take
    between the shortest length a_max allows (abrupt) and change_stretch times that."""
    m, dev = s.shape[0], s.device
    g = torch.ones_like(s)
    n_ev = torch.zeros(m, dtype=torch.long, device=dev)
    if params.change_prob <= 0 or params.change_max <= 0:
        return g, n_ev
    width = (end - start).clamp(min=0.0)
    has = torch.rand(m, device=dev, generator=generator) < params.change_prob
    drawn = torch.randint(1, params.change_max + 1, (m,), device=dev, generator=generator)
    room = torch.floor(width / params.change_min_part).long()
    n_ev = torch.where(has, torch.minimum(drawn, room), torch.zeros_like(drawn)).clamp(min=0)
    part = width / n_ev.clamp(min=1).float()
    pk = peak.clamp(min=1e-3)
    c_prev = torch.ones(m, device=dev)  # current plateau, fraction of peak
    a = params.a_max

    def step(c0, c1, s0, L):  # smoothstep from c0 to c1 over [s0, s0 + L]
        x = (s - s0.unsqueeze(1)) / L.clamp(min=1e-6).unsqueeze(1)
        return (c1 - c0).unsqueeze(1) * smoothstep(x)

    for i in range(params.change_max):
        active = i < n_ev
        p0 = start + i * part
        # new plateau, alternately slow and fast so that every event is a clear speed change: from a fast plateau
        # (> 0.65 peak) to [change_low, 0.55] x peak, from a slow one to [0.75, 1] x peak; the change is limited so
        # that one transition fits the part (speed <= peak along it)
        c_lo = _uniform((params.change_low, 0.55), m, dev, generator)
        c_hi = _uniform((0.75, 1.0), m, dev, generator)
        c_new = torch.where(c_prev > 0.65, c_lo, c_hi)
        d_cap = a * part / (_SMOOTHSTEP_DMAX * pk * pk)
        c_new = c_prev + (c_new - c_prev).clamp(min=-d_cap, max=d_cap)
        abrupt = torch.rand(m, device=dev, generator=generator) < params.abrupt_frac
        # level change: one transition, shortest length a_max allows or a random longer one, at a random place
        L_min = _transition_length(torch.maximum(c_prev, c_new) * pk, (c_new - c_prev) * pk, a).clamp(max=part)
        stretch = _uniform(params.change_stretch, m, dev, generator)
        L = torch.where(abrupt, L_min, torch.minimum(L_min * stretch, part))
        s0 = p0 + (part - L) * torch.rand(m, device=dev, generator=generator)
        g_change = step(c_prev, c_new, s0, L)
        # dip: down to a near-stop speed, dwell, up to c_new (fall back to the level change if it does not fit)
        c_stop = torch.minimum(_uniform(params.near_stop_speed, m, dev, generator) / pk, c_prev)
        dwell = _uniform(params.near_stop_dwell, m, dev, generator)
        L1 = _transition_length(c_prev * pk, (c_stop - c_prev) * pk, a)
        L2 = _transition_length(torch.maximum(c_new, c_stop) * pk, (c_new - c_stop) * pk, a)
        spare = part - L1 - L2 - dwell
        dip = (torch.rand(m, device=dev, generator=generator) < params.near_stop_frac) & (spare >= 0)
        spare = spare.clamp(min=0.0)
        # gentle dips: both transitions stretched like a level change, within the part
        e1 = L1 * (_uniform(params.change_stretch, m, dev, generator) - 1.0)
        e2 = L2 * (_uniform(params.change_stretch, m, dev, generator) - 1.0)
        fit = torch.where(abrupt, torch.zeros(m, device=dev), (spare / (e1 + e2).clamp(min=1e-9)).clamp(max=1.0))
        L1, L2 = L1 + fit * e1, L2 + fit * e2
        d0 = p0 + (part - L1 - dwell - L2) * torch.rand(m, device=dev, generator=generator)
        g_dip = step(c_prev, c_stop, d0, L1) + step(c_stop, c_new, d0 + L1 + dwell, L2)
        g = g + torch.where((active & dip).unsqueeze(1), g_dip, torch.where(active.unsqueeze(1), g_change,
                                                                               torch.zeros_like(g)))
        c_prev = torch.where(active, c_new, c_prev)
    return g.clamp(min=0.0, max=1.0), n_ev


def _bend_segment(head, tangent, q_cur, L, params, generator):
    """Cubic Bezier from `head` with start tangent `tangent`. Returns points (m, F+1, 3), quats, end tangent."""
    m, dev, F = head.shape[0], head.device, params.fine
    chord = cone_sample(tangent, params.bend_deg, generator) if params.bend_deg > 0 else tangent
    t_end = cone_sample(chord, params.bend_deg, generator) if params.bend_deg > 0 else chord
    p0, p3 = head, head + L.unsqueeze(-1) * chord
    p1, p2 = p0 + (L / 3.0).unsqueeze(-1) * tangent, p3 - (L / 3.0).unsqueeze(-1) * t_end
    u = torch.linspace(0.0, 1.0, F + 1, device=dev).view(1, -1, 1)
    a, b, c, d = (p.unsqueeze(1) for p in (p0, p1, p2, p3))
    pts = (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u ** 2 * c + u ** 3 * d
    arc = torch.cat([torch.zeros(m, 1, device=dev), (pts[:, 1:] - pts[:, :-1]).norm(dim=-1).cumsum(dim=1)], dim=1)
    frac = arc / arc[:, -1:].clamp(min=1e-9)
    q_end = quat_mul_xyzw(random_rotation_xyzw(m, params.rot_max_deg, dev, generator), q_cur)
    quats = quat_slerp_xyzw(q_cur.unsqueeze(1).expand(m, F + 1, 4), q_end.unsqueeze(1).expand(m, F + 1, 4), frac)
    return pts, quats, t_end


def _arc_segment(head, tangent, q_cur, L, params, generator):
    """Rigid rotation of the tool about a pivot: the head moves on a circle of radius rho, tangent to `tangent`."""
    m, dev, F = head.shape[0], head.device, params.fine
    rho = _uniform(params.arc_radius, m, dev, generator)
    theta = torch.minimum(L / rho, torch.full_like(L, math.radians(params.arc_max_deg)))
    # radius direction n (pivot -> head), perpendicular to the tangent: along the handle (wrist-like) or random
    x_w = quat_rotate_xyzw(q_cur, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(m, 3))
    n_handle = x_w - (x_w * tangent).sum(-1, keepdim=True) * tangent
    n_rand = any_perpendicular(tangent)
    phi = (2.0 * torch.rand(m, device=dev, generator=generator) - 1.0) * math.pi
    n_rand = torch.cos(phi).unsqueeze(-1) * n_rand + torch.sin(phi).unsqueeze(-1) * torch.cross(tangent, n_rand, dim=-1)
    use_handle = (torch.rand(m, device=dev, generator=generator) < params.arc_pivot_on_handle) & (
        n_handle.norm(dim=-1) > 0.2
    )
    n = _unit(torch.where(use_handle.unsqueeze(-1), n_handle, n_rand))
    axis = torch.cross(n, tangent, dim=-1)  # rotating n about this axis turns it toward the tangent
    center = head - rho.unsqueeze(-1) * n
    u = torch.linspace(0.0, 1.0, F + 1, device=dev).view(1, -1)
    ang = theta.unsqueeze(-1) * u  # (m, F+1)
    pts = center.unsqueeze(1) + rho.view(-1, 1, 1) * (
        torch.cos(ang).unsqueeze(-1) * n.unsqueeze(1) + torch.sin(ang).unsqueeze(-1) * tangent.unsqueeze(1)
    )
    q_rot = quat_from_axis_angle_xyzw(axis.unsqueeze(1).expand(m, F + 1, 3), ang)
    quats = quat_mul_xyzw(q_rot, q_cur.unsqueeze(1).expand(m, F + 1, 4))
    t_end = -torch.sin(theta).unsqueeze(-1) * n + torch.cos(theta).unsqueeze(-1) * tangent
    return pts, quats, t_end


def sample_motion_chunks(
    set_pos: Tensor,
    set_quat: Tensor,
    head_offset: Tensor,
    head_axis: Tensor,
    head_axis_symmetric: Tensor,
    volume_min: Tensor,
    volume_max: Tensor,
    params: TrajParams,
    generator: Optional[torch.Generator] = None,
):
    """Sample one motion chunk per env, starting at rest from the set pose.

    set_pos (N, 3), set_quat (N, 4): the chunk's set pose (tool frame), an official delta goal.
    head_offset (N, 3), head_axis (N, 3), head_axis_symmetric (N,): as in velocity_goals.sample_velocity_goals.

    Returns a dict (first feasible of `tries` candidates per env):
      feasible (N,) bool
      set_quat (N, 4)   possibly turned so the head faces a downward start direction
      wp_pos (N, K, 3), wp_quat (N, K, 4)   tool-frame waypoint poses (K = k_max; entries past n_wp repeat the end)
      wp_vel (N, K, 3)  head velocity at each waypoint (0 at the end stop)
      wp_tan (N, K, 3)  unit path tangent at each waypoint (defined even where the speed is 0)
      wp_head (N, K, 3) head center at each waypoint
      wp_s (N, K)       arc length from the set pose's head center
      n_wp (N,) long    number of valid waypoints; waypoint n_wp - 1 is the end stop
      length (N,)       head path length (m)
      is_down (N,) bool
      n_arc (N,) long   number of arc segments
      n_changes (N,) long  number of speed-change events (speed_change_profile; 0 unless change_prob > 0)
    """
    n = set_pos.shape[0]
    t = params.tries
    dev = set_pos.device
    m = n * t
    F = params.fine
    S_max = params.n_seg_max

    def rep(x):
        return x.unsqueeze(1).expand(n, t, *x.shape[1:]).reshape(m, *x.shape[1:])

    p_set, q_set = rep(set_pos), rep(set_quat)
    r_head, axis_l, sym = rep(head_offset), rep(head_axis), rep(head_axis_symmetric)

    # --- start direction (as v1/v2: cone around the head's face axis, or a steep downward strike) ---
    is_down = torch.rand(m, device=dev, generator=generator) < params.down_frac
    axis_w = quat_rotate_xyzw(q_set, axis_l)
    down_c = torch.zeros(m, 3, device=dev)
    down_c[:, 2] = -1.0
    cap = math.degrees(math.acos(min(1.0, max(-1.0, -params.down_max_z))))
    d_down = cone_sample(down_c, cap, generator)
    flip_rand = (torch.rand(m, device=dev, generator=generator) < 0.5) & sym
    flip_down = sym & ((axis_w * d_down).sum(-1) < 0)
    axis_w = torch.where(torch.where(is_down, flip_down, flip_rand).unsqueeze(-1), -axis_w, axis_w)
    d_norm = cone_sample(axis_w, params.cone_deg, generator)
    ang = torch.acos((axis_w * d_down).sum(-1).clamp(-1.0, 1.0))
    excess = (ang - math.radians(params.cone_deg)).clamp(min=0.0)
    rot_axis = torch.cross(axis_w, d_down, dim=-1)
    rot_axis = torch.where((rot_axis.norm(dim=-1) < 1e-6).unsqueeze(-1), any_perpendicular(axis_w), rot_axis)
    q_turned = quat_mul_xyzw(quat_from_axis_angle_xyzw(rot_axis, excess), q_set)
    q_set = torch.where(is_down.unsqueeze(-1), q_turned / q_turned.norm(dim=-1, keepdim=True), q_set)
    tangent = torch.where(is_down.unsqueeze(-1), d_down, d_norm)

    # --- segments with continuous tangents; inactive segments (j >= n_seg) have zero length ---
    n_seg = torch.randint(1, S_max + 1, (m,), device=dev, generator=generator)
    head = p_set + quat_rotate_xyzw(q_set, r_head)
    q_cur = q_set
    pts_all, quats_all = [head.unsqueeze(1)], [q_cur.unsqueeze(1)]
    n_arc = torch.zeros(m, device=dev).long()
    for j in range(S_max):
        active = j < n_seg
        L = _uniform(params.seg_len, m, dev, generator) * active.float()
        b_pts, b_q, b_tend = _bend_segment(head, tangent, q_cur, L, params, generator)
        if params.p_arc > 0 and params.arc_max_deg > 0:
            a_pts, a_q, a_tend = _arc_segment(head, tangent, q_cur, L, params, generator)
            is_arc = (torch.rand(m, device=dev, generator=generator) < params.p_arc) & active
            sel = is_arc.view(-1, 1, 1)
            seg_pts = torch.where(sel, a_pts, b_pts)
            seg_q = torch.where(sel, a_q, b_q)
            t_end = torch.where(is_arc.unsqueeze(-1), a_tend, b_tend)
            n_arc = n_arc + is_arc.long()
        else:
            seg_pts, seg_q, t_end = b_pts, b_q, b_tend
        # inactive: hold the last point / orientation / tangent
        hold = (~active).view(-1, 1, 1)
        seg_pts = torch.where(hold, head.unsqueeze(1).expand(m, F + 1, 3), seg_pts)
        seg_q = torch.where(hold, q_cur.unsqueeze(1).expand(m, F + 1, 4), seg_q)
        pts_all.append(seg_pts[:, 1:])
        quats_all.append(seg_q[:, 1:])
        head, q_cur = seg_pts[:, -1], seg_q[:, -1]
        tangent = torch.where(active.unsqueeze(-1), _unit(t_end), tangent)

    path = torch.cat(pts_all, dim=1)  # (m, S_max*F + 1, 3) head centers
    path_q = torch.cat(quats_all, dim=1)
    arc = torch.cat([torch.zeros(m, 1, device=dev), (path[:, 1:] - path[:, :-1]).norm(dim=-1).cumsum(dim=1)], dim=1)
    total = arc[:, -1]

    # --- waypoints: n_wp equal steps of about `spacing` (no sliver step), the last one at the end of the path ---
    K = params.k_max
    n_wp = torch.ceil(total / params.spacing - 0.5).long().clamp(1, K)
    step = total / n_wp.float()
    k = torch.arange(1, K + 1, device=dev).unsqueeze(0).float()
    s_k = torch.minimum(k * step.unsqueeze(1), total.unsqueeze(1))  # (m, K)
    ge = arc.unsqueeze(1) >= (s_k.unsqueeze(-1) - 1e-9)
    idx = torch.argmax(ge.float(), dim=-1).clamp(min=1)
    rows = torch.arange(m, device=dev).unsqueeze(1).expand(m, K)
    a0, a1 = arc[rows, idx - 1], arc[rows, idx]
    w = ((s_k - a0) / (a1 - a0).clamp(min=1e-9)).clamp(0.0, 1.0)
    x0, x1 = path[rows, idx - 1], path[rows, idx]
    wp_head = x0 + w.unsqueeze(-1) * (x1 - x0)
    wp_quat = quat_slerp_xyzw(path_q[rows, idx - 1], path_q[rows, idx], w)
    tan = _unit(x1 - x0)

    # --- speed: smooth window (quintic ramps from and back to rest), peak capped by the acceleration limit ---
    up = _uniform(params.ramp_up, m, dev, generator) * total
    down = _uniform(params.ramp_down, m, dev, generator) * total
    if params.change_prob > 0 and params.change_max > 0:
        # candidates for speed changes draw shorter start / end ramps (never below the shortest ones), so that the
        # stretch between them has room for the events; the rest keep v4.1's ramps
        cand = torch.rand(m, device=dev, generator=generator) < params.change_prob
        scale = params.change_ramp_scale
        up = torch.where(cand, torch.maximum(up * scale, params.ramp_up[0] * total), up)
        down = torch.where(cand, torch.maximum(down * scale, params.ramp_down[0] * total), down)
    peak = _uniform(params.peak_frac, m, dev, generator) * params.v_max
    if params.abrupt_frac > 0:
        shortest = _SMOOTHSTEP_SSP_MAX * peak * peak / params.a_max  # ramp length at which S S' peaks at a_max
        abrupt_up = _uniform((0.0, 1.0), m, dev, generator) < params.abrupt_frac
        abrupt_down = _uniform((0.0, 1.0), m, dev, generator) < params.abrupt_frac
        up = torch.where(abrupt_up, torch.minimum(shortest, up), up)
        down = torch.where(abrupt_down, torch.minimum(shortest, down), down)
    # d(v^2)/ds <= 2 a_max on both ramps (max of S S' is _SMOOTHSTEP_SSP_MAX)
    peak = torch.minimum(peak, torch.sqrt(params.a_max * torch.minimum(up, down) / _SMOOTHSTEP_SSP_MAX))
    s = s_k
    window = smoothstep(s / up.unsqueeze(1).clamp(min=1e-9)) * smoothstep(
        (total.unsqueeze(1) - s) / down.unsqueeze(1).clamp(min=1e-9)
    )
    v = peak.unsqueeze(1) * window
    n_changes = torch.zeros(m, dtype=torch.long, device=dev)
    if params.change_prob > 0 and params.change_max > 0:
        # events only for the candidates above (prob 1 here: the share was drawn there)
        cp = TrajParams(**{**params.__dict__, "change_prob": 1.0})
        g_sp, n_changes = speed_change_profile(s, up, total - down, peak, cp, generator)
        n_changes = torch.where(cand, n_changes, torch.zeros_like(n_changes))
        v = v * torch.where(cand.unsqueeze(1), g_sp, torch.ones_like(g_sp))
    valid = k <= n_wp.unsqueeze(1).float()
    v = torch.where(valid, v, torch.zeros_like(v))
    v[rows[:, 0], n_wp - 1] = 0.0  # end stop
    wp_vel = v.unsqueeze(-1) * tan

    # --- tool-frame poses, and copies of the end stop past n_wp ---
    wp_pos = wp_head - quat_rotate_xyzw(wp_quat, r_head.unsqueeze(1).expand(m, K, 3))
    end = (n_wp - 1).unsqueeze(1).expand(m, K)
    pad = ~valid
    for x in (wp_pos, wp_quat, wp_head, wp_vel, tan):
        x[pad] = x[rows, end][pad]
    s_k = torch.where(valid, s_k, total.unsqueeze(1).expand(m, K))

    # --- feasibility ---
    vmin, vmax = volume_min.view(1, 1, 3), volume_max.view(1, 1, 3)
    mg = params.volume_margin
    inside = ((wp_pos >= vmin - mg) & (wp_pos <= vmax + mg)).all(-1) | pad
    above = (wp_head[..., 2] >= params.min_head_z) | pad
    end_pos = wp_pos[rows[:, 0], n_wp - 1]
    end_inside = ((end_pos >= volume_min.view(1, 3)) & (end_pos <= volume_max.view(1, 3))).all(-1)
    set_head_ok = (p_set + quat_rotate_xyzw(q_set, r_head))[:, 2] >= params.min_head_z
    ok = inside.all(-1) & above.all(-1) & end_inside & set_head_ok

    ok = ok.view(n, t)
    first = torch.argmax(ok.float(), dim=1)
    pick = torch.arange(n, device=dev) * t + first
    return dict(
        feasible=ok.any(dim=1),
        set_quat=q_set[pick],
        wp_pos=wp_pos[pick],
        wp_quat=wp_quat[pick],
        wp_vel=wp_vel[pick],
        wp_tan=tan[pick],
        wp_head=wp_head[pick],
        wp_s=s_k[pick],
        n_wp=n_wp[pick],
        length=total[pick],
        is_down=is_down[pick],
        n_arc=n_arc[pick],
        n_changes=n_changes[pick],
    )


# ----------------------------------------------------------------------------------------------------------------------
# Passing a moving waypoint (event-driven advance) and its reward terms
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class PassParams:
    eps_kp: float  # m, keypoint distance within which a pass counts as a success (with the velocity condition)
    sigma_pos: float  # m, q_pos = exp(-kp_dist / sigma_pos)
    sigma_v: float  # q_v = exp(-|dv| / (sigma_v * max(|v_g|, v_floor)))
    eps_v: float  # velocity success: |dv| < eps_v * max(|v_g|, v_floor)
    v_floor: float = 0.1  # m/s, so that slow waypoints near the ends are not judged on a tiny |v_g|
    abandon_dist: float = 0.15  # m, head farther than this from the waypoint's head center abandons the block
    reach_dist: float = 0.015  # m, keypoint distance that advances without crossing (kept below half the spacing so
    # the goal never moves on while the tool is still a waypoint or more behind; smoke test 1: eps_kp 6 cm > spacing)


def waypoint_pass(kp_dist: Tensor, head_pos: Tensor, head_vel: Tensor, wp_head: Tensor, wp_tan: Tensor,
                  wp_vel: Tensor, p: PassParams):
    """Per env (moving waypoint is the current goal). All (N,) except vectors (N, 3).

    reached: keypoint distance <= reach_dist. crossed: the head is past the waypoint's normal plane (along the tangent).
    passed = reached | crossed; abandon: head farther than abandon_dist from the waypoint (and not passed).
    success (at a pass): keypoint distance <= eps_kp and |dv| < eps_v * max(|v_g|, v_floor).
    """
    rel = head_pos - wp_head
    along = (rel * wp_tan).sum(-1)
    lateral = (rel - along.unsqueeze(-1) * wp_tan).norm(dim=-1)
    reached = kp_dist <= p.reach_dist
    crossed = along >= 0.0
    passed = reached | crossed
    abandon = (~passed) & (rel.norm(dim=-1) > p.abandon_dist)
    speed_ref = wp_vel.norm(dim=-1).clamp(min=p.v_floor)
    dv = (head_vel - wp_vel).norm(dim=-1)
    q_pos = torch.exp(-kp_dist / p.sigma_pos)
    q_v = torch.exp(-dv / (p.sigma_v * speed_ref))
    success = (kp_dist <= p.eps_kp) & (dv < p.eps_v * speed_ref)
    v_par = (head_vel * wp_tan).sum(-1)
    v_perp = (head_vel - v_par.unsqueeze(-1) * wp_tan).norm(dim=-1)
    return dict(reached=reached, crossed=crossed, passed=passed, abandon=abandon, q_pos=q_pos, q_v=q_v,
                success=success, lateral=lateral, along=along, dv_rel=dv / speed_ref,
                v_par_rel=v_par / speed_ref, v_perp_rel=v_perp / speed_ref)


# ----------------------------------------------------------------------------------------------------------------------
# Head velocity over a short window (v3.1). v3's one-step finite difference (1/60 s) turned millimetre jitter of the
# held tool into velocity errors of about half the goal speed (fd_vs_analytic 0.48, v_perp 0.52 at 1.2 cm lateral
# offset), see devlog section 20.
# ----------------------------------------------------------------------------------------------------------------------
def push_head_history(hist: Tensor, hist_n: Tensor, pos: Tensor) -> Tuple[Tensor, Tensor]:
    """hist (N, H, 3): hist[:, j] is the head position j control steps ago. hist_n (N,): valid entries (0 after a
    reset). Returns the history with `pos` as the newest entry."""
    hist = torch.cat([pos.unsqueeze(1), hist[:, :-1]], dim=1)
    return hist, (hist_n + 1).clamp(max=hist.shape[1])


def windowed_velocity(hist: Tensor, hist_n: Tensor, k: int, dt: float, fallback: Tensor) -> Tensor:
    """Average head velocity over the last k control steps: (p_t - p_{t-k}) / (k dt). Right after a reset, the window
    shrinks to the steps available; with none (hist_n <= 1), `fallback` (the analytic estimate) is used."""
    k_eff = (hist_n - 1).clamp(min=0, max=k)
    rows = torch.arange(hist.shape[0], device=hist.device)
    v = (hist[rows, 0] - hist[rows, k_eff]) / (k_eff.clamp(min=1).float().unsqueeze(-1) * dt)
    return torch.where((k_eff > 0).unsqueeze(-1), v, fallback)


def preview_indices(next_idx: Tensor, n_wp: Tensor, offsets) -> Tensor:
    """Waypoint indices to preview, (N, len(offsets)). next_idx is the lookahead waypoint (offset 1); offset o is
    o - 1 waypoints after it, clamped to the block's end stop (which has zero velocity)."""
    idx = torch.stack([next_idx + (int(o) - 1) for o in offsets], dim=-1)
    return torch.minimum(idx, (n_wp - 1).unsqueeze(-1))


def regression_stats(n: float, sx: float, sy: float, sxx: float, sxy: float, syy: float) -> Tuple[float, float]:
    """Least-squares slope of y on x and the correlation, from running sums (python floats). (nan, nan) if degenerate.

    Used for the cruise-speed check (v3.1): x = commanded speed, y = head speed along the path, over passes in the
    cruise part of blocks. Blocks get different peak speeds, so a slope near 1 means the policy changes its speed with
    the command (it uses the velocity input); a policy that ignores it moves every block at its own pace (slope ~0).
    """
    vx = n * sxx - sx * sx
    vy = n * syy - sy * sy
    cxy = n * sxy - sx * sy
    if n < 2 or vx <= 1e-12:
        return float("nan"), float("nan")
    slope = cxy / vx
    corr = cxy / math.sqrt(vx * vy) if vy > 1e-12 else float("nan")
    return slope, corr


def waypoint_angular_velocity(wp_quat: Tensor, wp_vel: Tensor, wp_s: Tensor, n_wp: Tensor,
                              v_min: float = 0.02) -> Tensor:
    """Goal angular velocity (world frame, rad/s) while approaching each waypoint, (N, K, 3).

    Waypoint k is approached from k - 1, so omega_k = rotvec(q_k * q_{k-1}^-1) / dt_k with
    dt_k = (s_k - s_{k-1}) / max((|v_{k-1}| + |v_k|) / 2, v_min); waypoint 0 takes the segment 0 -> 1. Entries past the
    end stop are 0. (v3.1 pilot: the tool turned at ~1.8 rad/s on blocks that ask for none.)
    """
    q0, q1 = wp_quat[:, :-1], wp_quat[:, 1:]
    conj = q0 * torch.tensor([-1.0, -1.0, -1.0, 1.0], device=wp_quat.device)
    dq = quat_mul_xyzw(q1, conj)
    dq = torch.where(dq[..., 3:4] < 0, -dq, dq)  # shortest rotation
    xyz = dq[..., :3]
    sin_half = xyz.norm(dim=-1)
    angle = 2.0 * torch.atan2(sin_half, dq[..., 3])
    rotvec = xyz * (angle / sin_half.clamp(min=1e-9)).unsqueeze(-1)
    speed = wp_vel.norm(dim=-1)
    v_avg = (0.5 * (speed[:, :-1] + speed[:, 1:])).clamp(min=v_min)
    dt = (wp_s[:, 1:] - wp_s[:, :-1]).clamp(min=1e-6) / v_avg
    seg = rotvec / dt.unsqueeze(-1)  # segment k -> k + 1, (N, K - 1, 3)
    omega = torch.cat([seg[:, :1], seg], dim=1)  # waypoint 0: segment 0 -> 1; waypoint k >= 1: segment k - 1 -> k
    k = torch.arange(wp_quat.shape[1], device=wp_quat.device).unsqueeze(0)
    return omega * (k < n_wp.unsqueeze(1)).unsqueeze(-1).float()


def sliding_goal_fraction(head_pos: Tensor, wp_head: Tensor, prev_head: Tensor, wp_tan: Tensor,
                          min_ds: float = 0.01) -> Tensor:
    """Sliding goal (v3.1, goalSlide): the pose shown to the policy is waypoint idx + f between idx and idx + 1, with
    f = clamp(1 + along / ds, 0, 1), along the head's signed distance past waypoint idx along its tangent and ds the
    spacing to the previous waypoint. The shown goal thus stays about one spacing ahead of the head and moves
    continuously: when the goal advances (f = 1 on idx -> f = 0 on idx + 1) it is the same pose.

    Pilots: with a goal that jumps 3 cm at every waypoint, the released policy surges (speed 0.6 of the goal speed just
    after a jump, 1.0 just before the next one; CV ~0.85), also with deterministic actions.
    """
    along = ((head_pos - wp_head) * wp_tan).sum(-1)
    ds = (wp_head - prev_head).norm(dim=-1).clamp(min=min_ds)
    return (1.0 + along / ds).clamp(0.0, 1.0)


# ----------------------------------------------------------------------------------------------------------------------
# Time-indexed reference (v4, devlog section 23): the moving part of a block is followed in time, not waypoint by
# waypoint. Event-driven goals paid for rushing (the next goals came sooner); a clock does not.
# ----------------------------------------------------------------------------------------------------------------------
def waypoint_times(wp_s: Tensor, wp_vel: Tensor, n_wp: Tensor, v_min: float = 0.02) -> Tensor:
    """Scheduled time (s, from the start of the block, at rest at s = 0) of every waypoint, (N, K).

    dt_k = (s_k - s_{k-1}) / max((|v_{k-1}| + |v_k|) / 2, v_min), with s_{-1} = 0 and v_{-1} = 0. The mean of the two
    speeds is exact for constant acceleration (v = sqrt(2 a s) from rest gives a mean of v / 2). Entries past the end
    stop repeat the end stop's time.
    """
    speed = wp_vel.norm(dim=-1)
    s_prev = torch.cat([torch.zeros_like(wp_s[:, :1]), wp_s[:, :-1]], dim=1)
    v_prev = torch.cat([torch.zeros_like(speed[:, :1]), speed[:, :-1]], dim=1)
    dt = (wp_s - s_prev).clamp(min=0.0) / (0.5 * (v_prev + speed)).clamp(min=v_min)
    k = torch.arange(wp_s.shape[1], device=wp_s.device).unsqueeze(0)
    dt = dt * (k < n_wp.unsqueeze(1)).float()
    return torch.cumsum(dt, dim=1)


def reference_segment(times: Tensor, n_wp: Tensor, tau: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Where the reference is at time tau (N,): between waypoint k - 1 (the block start for k = 0) and waypoint k, at
    time fraction f in [0, 1] of that segment, which lasts seg_dt seconds. Returns (k, f, seg_dt). Past the end stop:
    k = n_wp - 1, f = 1."""
    n, K = times.shape
    j = torch.arange(K, device=times.device).unsqueeze(0)
    valid = j < n_wp.unsqueeze(1)
    k = ((times <= tau.unsqueeze(1)) & valid).sum(dim=1)
    k = torch.minimum(k, n_wp - 1)
    rows = torch.arange(n, device=times.device)
    t_k = times[rows, k]
    t_prev = torch.where(k > 0, times[rows, (k - 1).clamp(min=0)], torch.zeros_like(t_k))
    seg_dt = (t_k - t_prev).clamp(min=1e-6)
    f = ((tau - t_prev) / seg_dt).clamp(0.0, 1.0)
    return k, f, seg_dt


def interpolate_reference(k: Tensor, f: Tensor, seg_dt: Tensor, start_pos: Tensor, start_quat: Tensor,
                          start_head: Tensor, wp_pos: Tensor, wp_quat: Tensor, wp_head: Tensor, wp_vel: Tensor,
                          wp_tan: Tensor) -> dict:
    """Reference between waypoint k - 1 (the block start, at rest, for k = 0) and waypoint k at time fraction f.

    Head: cubic Hermite between the two waypoints with their velocities (x seg_dt) as end tangents, so the head
    position and the head velocity come from the same curve (velocity = its time derivative, equal to the waypoint
    velocities at both ends). Interpolating the position linearly instead would move the head at the segment's mean
    speed along the chord, off the velocity reference by up to half the speed change and, on tight arcs, ~10 deg in
    direction. Tool orientation: slerp at the fraction of distance covered, g = (s0 f + (s1 - s0) f^2 / 2) / mean speed.
    Tool position: lerp at g (the env rebuilds it from the head and the orientation). Returns pose, head, velocity,
    unit direction of motion, k."""
    rows = torch.arange(k.shape[0], device=k.device)
    kp = (k - 1).clamp(min=0)
    first = (k == 0).unsqueeze(-1)
    p0 = torch.where(first, start_pos, wp_pos[rows, kp])
    q0 = torch.where(first, start_quat, wp_quat[rows, kp])
    h0 = torch.where(first, start_head, wp_head[rows, kp])
    v0 = torch.where(first, torch.zeros_like(start_pos), wp_vel[rows, kp])
    p1, q1, h1, v1 = wp_pos[rows, k], wp_quat[rows, k], wp_head[rows, k], wp_vel[rows, k]
    s0, s1 = v0.norm(dim=-1), v1.norm(dim=-1)
    mean = 0.5 * (s0 + s1)
    g = torch.where(mean > 1e-4, (s0 * f + 0.5 * (s1 - s0) * f * f) / mean.clamp(min=1e-4), f).clamp(0.0, 1.0)
    gu = g.unsqueeze(-1)
    fu = f.unsqueeze(-1)
    T = seg_dt.unsqueeze(-1)
    f2, f3 = fu * fu, fu * fu * fu
    head = ((2 * f3 - 3 * f2 + 1) * h0 + (f3 - 2 * f2 + fu) * T * v0 + (-2 * f3 + 3 * f2) * h1
            + (f3 - f2) * T * v1)
    vel = ((6 * f2 - 6 * fu) * h0 / T + (3 * f2 - 4 * fu + 1) * v0 + (-6 * f2 + 6 * fu) * h1 / T
           + (3 * f2 - 2 * fu) * v1)
    seg = h1 - h0
    seg_n = seg.norm(dim=-1, keepdim=True)
    chord = torch.where(seg_n > 1e-6, seg / seg_n.clamp(min=1e-6), wp_tan[rows, k])
    vn = vel.norm(dim=-1, keepdim=True)
    tan = torch.where(vn > 1e-4, vel / vn.clamp(min=1e-4), chord)
    return dict(pos=p0 + (p1 - p0) * gu, quat=quat_slerp_xyzw(q0, q1, g), head=head, vel=vel, tan=tan, k=k)


def velocity_window_centre(hist_n: Tensor, window: int, legacy: bool = False) -> Tensor:
    """Control steps back from now at which windowed_velocity's estimate is centred, per env (float).

    windowed_velocity averages over the last k_eff = min(hist_n - 1, window) steps, (p_t - p_{t-k}) / (k dt): that is the
    velocity k_eff / 2 steps ago (exactly, for constant acceleration). legacy: the v3.1-v4.2 value 0.5 (window - 1),
    half a step too recent, which charges a perfect follower a dt / 2 whenever the reference accelerates (devlog 32.1).
    With no history (k_eff 0) the analytic velocity of now is used: 0."""
    if legacy:
        return torch.full(hist_n.shape, 0.5 * (window - 1), device=hist_n.device)
    return 0.5 * (hist_n - 1).clamp(min=0, max=window).float()


def tracking_kernel(err: Tensor, scale: Tensor, scale_wide: float, wide_share: float) -> Tuple[Tensor, Tensor]:
    """Tracking quality in (0, 1] and its narrow part: (1 - s) exp(-err / scale) + s exp(-err / scale_wide), s =
    wide_share. The narrow kernel's scale follows the block level (down to the success thresholds at level 1); the wide
    one keeps a slope where the narrow one is flat (v4.3, devlog section 33). wide_share 0: the narrow kernel alone."""
    narrow = torch.exp(-err / scale)
    if wide_share <= 0:
        return narrow, narrow
    return (1.0 - wide_share) * narrow + wide_share * torch.exp(-err / scale_wide), narrow


def phase_window(a_ref: Tensor, is_move: Tensor, since: Tensor, last: Tensor, accel: float, settle_steps: int):
    """One control step of the v4.2 phase weighting (devlog section 31), per env.

    transient: moving and |a_ref| > accel (the reference accelerates or decelerates along the path).
    since: control steps since the last transient step of the block (0 on one; counts moving steps only; the caller
    sets it large at a block start). last: sign of that phase (+1 accelerating, -1 decelerating, 0 none yet).
    settle: moving, not transient, after a transient phase of this block, at most settle_steps steps after it.
    Returns (transient, settle, since, last)."""
    transient = is_move & (a_ref.abs() > accel)
    last = torch.where(transient, torch.sign(a_ref).long(), last)
    since = torch.where(transient, torch.zeros_like(since), since + is_move.long())
    settle = is_move & ~transient & (last != 0) & (since <= settle_steps)
    return transient, settle, since, last


def draw_block_levels(n: int, level_max: float, device, grid: float = 0.1,
                      generator: Optional[torch.Generator] = None) -> Tensor:
    """Difficulty level of each of n new blocks: uniform in [0, level_max], rounded to `grid` (so blocks can be sampled
    in a few groups, one TrajParams per group) and never above level_max (devlog section 27)."""
    u = torch.rand(n, device=device, generator=generator) * level_max
    return (torch.floor(u / grid + 0.5) * grid).clamp(max=level_max)
