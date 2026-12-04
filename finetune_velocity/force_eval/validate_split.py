"""Force-task evaluation, checks for README section 29.4, without the robot.

The first full run (29.3) showed that after contact the policies keep pressing (gauge push 3-13 N), so the gauge
impulse and the nail depth mostly measured the push. Two checks of the remedies, with the real hammers in the strike
orientation, starting 1 cm above P and moving down at v* (free bodies, gravity off, as in replay_strike.py):

1. Gauge (K 900 N/m): after first contact a downward force is added to the hammer, as the arm presses: none, 5 N,
   12 N at once, or 12 N ramped up over 0.1 s. strike_eval_lib.impact_push_split should give the same impact impulse
   with and without the push (the no-push J100 is the reference) and the push force that was applied.
2. Nail: hold force 2 / 10 / 20 N, the same pushes (none, 12 N), and the hammer's mass x1 or x5 (x5 stands in for the
   arm behind a held hammer). Which combinations drive the nail, and how far within 100 ms and 0.5 s: with a 20 N
   hold, a 12 N push alone must not move it; the question is whether a strike at 0.2-0.4 m/s can.

    python finetune_velocity/force_eval/validate_split.py
"""
# isort: off
from isaacgym import gymapi, gymtorch
import torch
# isort: on

import json
import math
import os
import time

import numpy as np

import strike as st
import strike_eval_lib as lib
from validate_measurement import DT, GAUGE_M, NAIL_DAMPING, make_sim

HERE = os.path.dirname(os.path.abspath(__file__))
SPEEDS = (0.2, 0.3, 0.4)
K_GAUGE = 900.0
C_GAUGE = 2 * math.sqrt(K_GAUGE * GAUGE_M)
GAP = 0.01
STEPS = 60
GAUGE_PUSHES = ("none", "5N", "12N", "12N ramp")
NAIL_HOLDS = (2.0, 10.0, 20.0)
NAIL_PUSHES = ("none", "12N")
MASS_MULT = (1.0, 5.0)


def push_at(kind: str, t_since_contact: float) -> float:
    if kind == "none" or t_since_contact < 0:
        return 0.0
    f = 5.0 if kind == "5N" else 12.0
    return f * min(1.0, t_since_contact / 0.1) if kind.endswith("ramp") else f


def main():
    gym, sim = make_sim(2, 0)
    o = gymapi.AssetOptions()
    o.fix_base_link = True
    o.disable_gravity = True
    gauge_asset = gym.load_asset(sim, os.path.join(HERE, "assets"), "gauge_plate.urdf", o)
    nail_asset = gym.load_asset(sim, os.path.join(HERE, "assets"), "nail_test.urdf", o)
    hammer_assets = {}
    for name, hm in st.HAMMERS.items():
        ho = gymapi.AssetOptions()  # as the SimToolReal env loads objects
        ho.collapse_fixed_joints = True
        ho.replace_cylinder_with_capsule = True
        ho.disable_gravity = True
        hammer_assets[name] = gym.load_asset(sim, str(st.REPO / "assets"), hm.urdf, ho)

    cases = []
    for name in st.HAMMERS:
        for v in SPEEDS:
            for p in GAUGE_PUSHES:
                cases.append({"hammer": name, "speed": v, "kind": "gauge", "push": p, "mass_mult": 1.0})
            for h in NAIL_HOLDS:
                for p in NAIL_PUSHES:
                    for m in MASS_MULT:
                        cases.append({"hammer": name, "speed": v, "kind": "nail", "hold": h, "push": p, "mass_mult": m})

    lower, upper = gymapi.Vec3(-0.6, -0.6, 0), gymapi.Vec3(0.6, 0.6, 1.0)
    for i, c in enumerate(cases):
        hm = st.HAMMERS[c["hammer"]]
        P = st.make_strike(c["hammer"], v_star=c["speed"])["contact"]
        c["P"] = P
        env = gym.create_env(sim, lower, upper, 8)
        c["env"] = env
        c["fix"] = gym.create_actor(env, gauge_asset if c["kind"] == "gauge" else nail_asset,
                                    gymapi.Transform(p=gymapi.Vec3(*P)), "fixture", i, 0)
        props = gym.get_actor_dof_properties(env, c["fix"])
        props["friction"][0] = 0.0
        if c["kind"] == "gauge":
            props["driveMode"][0] = gymapi.DOF_MODE_POS
            props["stiffness"][0] = K_GAUGE
            props["damping"][0] = C_GAUGE
            props["effort"][0] = 1.0e4
        else:
            props["driveMode"][0] = gymapi.DOF_MODE_VEL
            props["stiffness"][0] = 0.0
            props["damping"][0] = NAIL_DAMPING
            props["effort"][0] = c["hold"]
        gym.set_actor_dof_properties(env, c["fix"], props)
        R = st.strike_rotation(hm)
        pos = P + np.array([0, 0, GAP]) - R @ np.asarray(hm.face)
        c["ham"] = gym.create_actor(env, hammer_assets[c["hammer"]],
                                    gymapi.Transform(p=gymapi.Vec3(*pos), r=gymapi.Quat(*st.quat_from_matrix(R))),
                                    "hammer", i, 0)
        rbp = gym.get_actor_rigid_body_properties(env, c["ham"])
        for b in rbp:
            b.mass *= c["mass_mult"]
        gym.set_actor_rigid_body_properties(env, c["ham"], rbp, True)
        c["mass"] = sum(b.mass for b in gym.get_actor_rigid_body_properties(env, c["ham"]))

    gym.prepare_sim(sim)
    root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    dof = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    rb = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)
    ids = []
    for c in cases:
        a = gym.get_actor_index(c["env"], c["ham"], gymapi.DOMAIN_SIM)
        c["ham_rb"] = gym.get_actor_rigid_body_index(c["env"], c["ham"], 0, gymapi.DOMAIN_SIM)
        c["dof"] = gym.get_actor_dof_index(c["env"], c["fix"], 0, gymapi.DOMAIN_SIM)
        root[a, 7:13] = 0.0
        root[a, 9] = -c["speed"]
        ids.append(a)
    idx = torch.tensor(ids, dtype=torch.int32, device=root.device)
    gym.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(root), gymtorch.unwrap_tensor(idx), len(ids))
    forces = torch.zeros((rb.shape[0], 3), device=rb.device)

    x = np.zeros((len(cases), STEPS))
    contact = [None] * len(cases)
    for t in range(STEPS):
        forces.zero_()
        for j, c in enumerate(cases):
            forces[c["ham_rb"], 2] = -push_at(c["push"], (t - contact[j]) * DT if contact[j] is not None else -1.0)
        gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(forces), None, gymapi.ENV_SPACE)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_dof_state_tensor(sim)
        q = dof[:, 0].cpu().numpy()
        for j, c in enumerate(cases):
            x[j, t] = q[c["dof"]]
            if contact[j] is None and x[j, t] < -lib.TOUCH:
                contact[j] = t

    out = []
    print("\n== 1. gauge: impact impulse with a push added after contact (reference: the same hammer without push)")
    print(f"{'hammer':14s} {'v':>4} {'m*v':>7} | " + " | ".join(f"{p:>8s}: J100   impact  push N" for p in GAUGE_PUSHES))
    for name in st.HAMMERS:
        for v in SPEEDS:
            row, ref = [], None
            for p in GAUGE_PUSHES:
                j = next(k for k, c in enumerate(cases)
                         if c["kind"] == "gauge" and c["hammer"] == name and c["speed"] == v and c["push"] == p)
                c, k = cases[j], contact[j]
                j100 = lib.gauge_impulse(x[j], k - 1, k + 6, K_GAUGE, C_GAUGE)
                split = lib.impact_push_split(x[j], k, STEPS, K_GAUGE, C_GAUGE)
                ref = j100 if p == "none" else ref
                row.append(f"{'':8s}  {j100:6.4f} {split['impact_impulse']:7.4f} {split['push_force']:6.2f}")
                out.append({**{kk: c[kk] for kk in ("hammer", "speed", "kind", "push", "mass")}, "contact_step": k,
                            "J100": j100, **split, "reference_J100": ref, "x": x[j].tolist()})
            m = cases[j]["mass"]
            print(f"{name:14s} {v:4.1f} {m * v:7.4f} | " + " | ".join(row))
    print("   (impact should match the 'none' column's J100, push the force applied)")

    print("\n== 2. nail: depth (mm) at 100 ms / 0.5 s after contact")
    print(f"{'hammer':14s} {'mass':>5} {'push':>5} {'hold':>5} | " + " | ".join(f"v {v:.1f}      " for v in SPEEDS))
    for name in st.HAMMERS:
        for m in MASS_MULT:
            for p in NAIL_PUSHES:
                for h in NAIL_HOLDS:
                    cells = []
                    for v in SPEEDS:
                        j = next(k for k, c in enumerate(cases) if c["kind"] == "nail" and c["hammer"] == name
                                 and c["speed"] == v and c["push"] == p and c["hold"] == h and c["mass_mult"] == m)
                        k = contact[j]
                        if k is None:  # the nail never moved: depth 0
                            d100 = d500 = 0.0
                        else:
                            d100, d500 = -x[j, min(k + 6, STEPS - 1)], -x[j, min(k + 30, STEPS - 1)]
                        cells.append(f"{1000 * d100:5.2f} / {1000 * d500:5.2f}")
                        out.append({**{kk: cases[j][kk] for kk in ("hammer", "speed", "kind", "push", "hold", "mass")},
                                    "contact_step": k, "depth_100": d100, "depth_500": d500})
                    print(f"{name:14s} {m:5.1f} {p:>5s} {h:5.0f} | " + " | ".join(cells))
    os.makedirs(st.REPO / "logs", exist_ok=True)
    path = st.REPO / "logs" / f"strike_split_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w") as f:
        json.dump({"K": K_GAUGE, "C": C_GAUGE, "cases": out}, f)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
