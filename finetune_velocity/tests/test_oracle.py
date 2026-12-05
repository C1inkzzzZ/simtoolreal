"""CPU tests of the scripted arm controller of the actuation-limit test (oracle_control.py, README section 32).

    python finetune_velocity/tests/test_oracle.py
"""
import importlib.util
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "oracle_control", os.path.join(HERE, "..", "..", "isaacgymenvs", "tasks", "simtoolreal", "oracle_control.py"))
oc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oc)


def _cross(a, b):
    return torch.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], -1)


def test_head_jacobian():
    """v_head = v_link + w x r for any joint velocity."""
    g = torch.Generator().manual_seed(0)
    jl = torch.randn(50, 6, 7, generator=g)
    r = torch.randn(50, 3, generator=g) * 0.3
    qd = torch.randn(50, 7, generator=g)
    v_link = (jl[:, 0:3] @ qd.unsqueeze(-1)).squeeze(-1)
    w = (jl[:, 3:6] @ qd.unsqueeze(-1)).squeeze(-1)
    vh = (oc.head_jacobian(jl, r) @ qd.unsqueeze(-1)).squeeze(-1)
    assert float((vh[:, 0:3] - (v_link + _cross(w, r))).abs().max()) < 1e-5
    assert float((vh[:, 3:6] - w).abs().max()) < 1e-5


def test_dls():
    """A full-rank 6 x 7 Jacobian reproduces the commanded twist (small damping); damping shrinks the solution."""
    g = torch.Generator().manual_seed(1)
    j = torch.randn(40, 6, 7, generator=g)
    x = torch.randn(40, 6, generator=g)
    qd = oc.dls(j, x, 1e-4)
    assert float(((j @ qd.unsqueeze(-1)).squeeze(-1) - x).abs().max()) < 1e-3
    assert bool((oc.dls(j, x, 1.0).norm(dim=-1) <= qd.norm(dim=-1) + 1e-6).all())


def _quat_from_rotvec(v):
    a = v.norm(dim=-1, keepdim=True)
    axis = v / a.clamp(min=1e-12)
    return torch.cat([axis * torch.sin(a / 2), torch.cos(a / 2)], -1)


def test_rotvec_error():
    """rotvec_error(exp(v) q, q) = v for |v| < pi, and 0 for the same orientation (also for -q)."""
    g = torch.Generator().manual_seed(2)
    q = torch.randn(60, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    v = torch.randn(60, 3, generator=g)
    v = v / v.norm(dim=-1, keepdim=True) * (torch.rand(60, 1, generator=g) * 3.0)
    qt = oc.quat_mul_xyzw(_quat_from_rotvec(v), q)
    assert float((oc.rotvec_error(qt, q) - v).abs().max()) < 1e-4
    assert float(oc.rotvec_error(q, q).abs().max()) < 1e-6
    assert float(oc.rotvec_error(-q, q).abs().max()) < 1e-6


def test_arm_actions():
    """rate mode: a = qdot / rate; lead mode: the next target (target + a rate dt) is q + qdot (dt + T); both clipped."""
    rate, dt = 0.52, 1 / 60
    q = torch.tensor([[0.1] * 7, [0.0] * 7])
    target = q + 0.002
    qdot = torch.tensor([[0.2] * 7, [5.0] * 7])
    a_rate = oc.arm_actions(qdot, q, target, rate, dt, torch.tensor([-1.0, -1.0]))
    assert float((a_rate[0] - 0.2 / rate).abs().max()) < 1e-6 and float(a_rate[1].min()) == 1.0
    T = torch.tensor([0.05, 0.05])
    a_lead = oc.arm_actions(qdot * 0.01, q, target, rate, dt, T)
    nxt = target + a_lead * rate * dt
    assert float((nxt - (q + qdot * 0.01 * (dt + 0.05))).abs().max()) < 1e-6
    stop = oc.arm_actions(torch.zeros(2, 7), q, q + 0.05, rate, dt, T)  # target far ahead, stop: pull back at the limit
    assert float(stop.max()) == -1.0


def test_groups():
    gr = oc.oracle_groups()
    assert len(gr) == 16 and len(set(gr)) == 16
    assert oc.group_label(0, gr).startswith("policy") and "rate" in oc.group_label(1, gr)
    assert "lead 0.20s" in oc.group_label(16, gr)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} tests passed")
