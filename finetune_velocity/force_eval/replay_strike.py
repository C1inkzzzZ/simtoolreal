"""Force-task evaluation, step 2: the strike geometry with the real hammers, without the robot (devlog section 29).

Each DexToolBench hammer, in the strike orientation of `strike.py` (face down), starts 1 cm above the contact point P
and moves straight down at v* (free body, gravity off, as the end of a strike's run-in). Under P: the force gauge
plate (spring + damper) or a nail held with F_hold. Checks:
  - the face, not another part of the head, touches first, at P (offset of the face from P at first contact);
  - the gauge impulse J = -K*sum(x)*dt - C*(x_end - x_start) equals the hammer's momentum change m*dv (as in 29.1,
    now with the hammers' decomposed collision meshes, whose contact is offset from their center of mass);
  - the nail's driven depth for each hold force and speed (to choose F_hold for these hammers).

    python finetune_velocity/force_eval/replay_strike.py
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
from validate_measurement import DT, GAUGE_M, NAIL_DAMPING, make_sim

HERE = os.path.dirname(os.path.abspath(__file__))
SPEEDS = (0.2, 0.3, 0.4)
HOLDS = (2.0, 5.0, 10.0, 20.0)
K_GAUGE = 900.0
C_GAUGE = 2 * math.sqrt(K_GAUGE * GAUGE_M)
GAP = 0.01
STEPS = 40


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
            cases.append({"hammer": name, "speed": v, "kind": "gauge"})
            for h in HOLDS:
                cases.append({"hammer": name, "speed": v, "kind": "nail", "hold": h})

    lower, upper = gymapi.Vec3(-0.6, -0.6, 0), gymapi.Vec3(0.6, 0.6, 1.0)
    for i, c in enumerate(cases):
        hm = st.HAMMERS[c["hammer"]]
        tr = st.make_strike(c["hammer"], v_star=c["speed"])
        P = tr["contact"]
        c["P"] = P
        env = gym.create_env(sim, lower, upper, 8)
        c["env"] = env
        asset = gauge_asset if c["kind"] == "gauge" else nail_asset
        c["fix"] = gym.create_actor(env, asset, gymapi.Transform(p=gymapi.Vec3(*P)), "fixture", i, 0)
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
        q = st.quat_from_matrix(R)
        face_start = P + np.array([0, 0, GAP])
        pos = face_start - R @ np.asarray(hm.face)
        pose = gymapi.Transform(p=gymapi.Vec3(*pos), r=gymapi.Quat(*q))
        c["ham"] = gym.create_actor(env, hammer_assets[c["hammer"]], pose, "hammer", i, 0)
        c["mass"] = sum(p.mass for p in gym.get_actor_rigid_body_properties(env, c["ham"]))

    gym.prepare_sim(sim)
    root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    rb = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    dof = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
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

    logs = [{"q": [], "vz": [], "face": [], "pose": []} for _ in cases]
    for _ in range(STEPS):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_rigid_body_state_tensor(sim)
        gym.refresh_dof_state_tensor(sim)
        rbc = rb.cpu().numpy()
        dofc = dof.cpu().numpy()
        for c, L in zip(cases, logs):
            s = rbc[c["ham_rb"]]
            R = st.matrix_from_quat(s[3:7])
            L["q"].append(float(dofc[c["dof"], 0]))
            L["vz"].append(float(s[9]))
            L["face"].append((s[:3] + R @ np.asarray(st.HAMMERS[c["hammer"]].face)).tolist())
            L["pose"].append(s[:7].tolist())

    out = []
    print("\n== force gauge: impulse vs hammer momentum change, and where the face is at first contact")
    print(f"{'hammer':14s} {'mass':>6} {'v':>5} | {'m*dv':>7} {'J gauge':>8} {'ratio':>6} | {'peak F':>7} | "
          f"{'contact step':>12} {'face offset mm (xy, z)':>24}")
    for c, L in zip(cases, logs):
        if c["kind"] != "gauge":
            continue
        q = np.array(L["q"])
        J = -K_GAUGE * q.sum() * DT - C_GAUGE * (q[-1] - 0.0)
        dp = c["mass"] * (L["vz"][-1] + c["speed"])
        k = int(np.argmax(q < -1e-5)) if (q < -1e-5).any() else -1
        off = np.array(L["face"][k]) - c["P"] if k >= 0 else np.full(3, np.nan)
        print(f"{c['hammer']:14s} {c['mass']:6.3f} {c['speed']:5.2f} | {dp:7.4f} {J:8.4f} "
              f"{J / dp if dp else float('nan'):6.3f} | {K_GAUGE * -q.min():7.2f} | {k:12d} "
              f"{1000 * np.hypot(off[0], off[1]):11.1f} {1000 * off[2]:+11.1f}")
        out.append({"hammer": c["hammer"], "kind": "gauge", "mass": c["mass"], "speed": c["speed"], "m_dv": dp, "J": J,
                    "q": L["q"], "vz": L["vz"], "face": L["face"], "P": c["P"].tolist()})
    print("\n== nail: driven depth (mm) by hold force")
    print(f"{'hammer':14s} {'v':>5} | " + " ".join(f"{h:>7.0f} N" for h in HOLDS))
    for name in st.HAMMERS:
        for v in SPEEDS:
            row = [L for c, L in zip(cases, logs) if c["kind"] == "nail" and c["hammer"] == name and c["speed"] == v]
            print(f"{name:14s} {v:5.2f} | " + " ".join(f"{-1000 * L['q'][-1]:9.2f}" for L in row))
    for c, L in zip(cases, logs):
        if c["kind"] == "nail":
            out.append({"hammer": c["hammer"], "kind": "nail", "hold": c["hold"], "speed": c["speed"], "q": L["q"]})
    os.makedirs("logs", exist_ok=True)
    path = f"logs/strike_replay_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w") as f:
        json.dump({"K": K_GAUGE, "C": C_GAUGE, "cases": out}, f)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
