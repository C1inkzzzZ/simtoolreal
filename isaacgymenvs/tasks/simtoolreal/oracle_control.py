"""Scripted arm controller for the actuation-limit test (README section 32). Torch only (no Isaac Gym), CPU-testable.

The question: how well can ANY arm command, given the same action pipeline as the policy, track the timed reference
through an abrupt stop? The policy's arm action a in [-1, 1] moves the arm's joint targets by a * rate * dt per control
step (rate = armMovingAverage * dofSpeedScale * armSpeedMult, about 0.52 rad/s at the v4 settings), and the joints
follow their targets through the simulator's PD drives. This controller knows the reference exactly (position,
velocity ahead in time, orientation, angular velocity) and maps a commanded head twist to joint velocities with the
arm's Jacobian; the hand keeps the policy's actions (it holds the tool).

  x_cmd = [v_ref(tau + lead) + kp (p_ref(tau) - p_head),  w_ref + kp rotvec(q_ref(tau) q_tool^-1)]
  qdot  = J_head^T (J_head J_head^T + damping^2 I)^-1 x_cmd                (damped least squares, 6 x 7)
  mode "rate":      a = qdot / rate                                      (the target moves at the commanded joint speed)
  mode "lead" (T):  a = (q + qdot (dt + T) - target) / (rate dt)          (the target is put T seconds ahead of the
                                                                          joints, then the drives pull them along;
                                                                          to stop, it is pulled back to the joints)
  a is clipped to [-1, 1] like the policy's.
"""
from typing import List, Tuple

import torch
from torch import Tensor


def skew(r: Tensor) -> Tensor:
    """(..., 3) -> (..., 3, 3) with skew(r) @ w = r x w."""
    z = torch.zeros_like(r[..., 0])
    return torch.stack([
        torch.stack([z, -r[..., 2], r[..., 1]], -1),
        torch.stack([r[..., 2], z, -r[..., 0]], -1),
        torch.stack([-r[..., 1], r[..., 0], z], -1),
    ], -2)


def head_jacobian(j_link: Tensor, r: Tensor) -> Tensor:
    """Jacobian (N, 6, n) of a point rigidly attached to a link, from the link's (N, 6, n) (rows: linear at the link
    origin, then angular) and r = point - link origin (N, 3): v_point = v_link + w x r = J_lin qdot - skew(r) J_ang qdot."""
    j_lin, j_ang = j_link[:, 0:3], j_link[:, 3:6]
    return torch.cat([j_lin - skew(r) @ j_ang, j_ang], dim=1)


def dls(j: Tensor, x: Tensor, damping: float) -> Tensor:
    """Damped least squares: qdot (N, n) = J^T (J J^T + d^2 I)^-1 x, J (N, m, n), x (N, m)."""
    m = j.shape[1]
    a = j @ j.transpose(1, 2) + (damping ** 2) * torch.eye(m, device=j.device, dtype=j.dtype)
    y = torch.linalg.solve(a, x.unsqueeze(-1))
    return (j.transpose(1, 2) @ y).squeeze(-1)


def quat_mul_xyzw(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], -1)


def quat_conj_xyzw(q: Tensor) -> Tensor:
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def rotvec_error(q_target: Tensor, q: Tensor) -> Tensor:
    """Rotation vector (N, 3) of q_target q^-1 (xyzw), shortest way: the rotation that takes q to q_target."""
    e = quat_mul_xyzw(q_target, quat_conj_xyzw(q))
    e = torch.where(e[..., 3:4] < 0, -e, e)
    s = e[..., :3].norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, e[..., 3:4])
    return torch.where(s > 1e-9, e[..., :3] / s.clamp(min=1e-12) * angle, 2.0 * e[..., :3])


def arm_actions(qdot: Tensor, q: Tensor, target: Tensor, rate: float, dt: float, lead_T: Tensor) -> Tensor:
    """Arm actions (N, 7) in [-1, 1]. lead_T (N,): < 0 for mode "rate", >= 0 for mode "lead" with that T (s)."""
    a_rate = qdot / rate
    a_lead = (q + qdot * (dt + lead_T.clamp(min=0.0)).unsqueeze(-1) - target) / (rate * dt)
    a = torch.where((lead_T < 0).unsqueeze(-1), a_rate, a_lead)
    return a.clamp(-1.0, 1.0)


def oracle_groups(modes=(-1.0, 0.05, 0.10, 0.20), leads=(0, 5), gains=(5.0, 15.0)) -> List[Tuple[float, int, float]]:
    """Controller settings, one per group: (lead_T, feed-forward lead in control steps, kp). Group 0 is the policy."""
    return [(m, ld, kp) for m in modes for ld in leads for kp in gains]


def group_label(g: int, groups) -> str:
    if g == 0:
        return "policy (v4.1 arm)"
    m, ld, kp = groups[g - 1]
    mode = "rate" if m < 0 else f"lead {m:.2f}s"
    return f"oracle {mode}, ff +{ld} steps, kp {kp:g}"
