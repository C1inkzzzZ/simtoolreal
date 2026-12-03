"""Force-task evaluation, step 1: how to measure impact force in Isaac Gym (README section 29).

No robot. Same physics settings as SimToolReal (60 Hz, 2 substeps, TGS, 8 position iterations). One env per case.

Run 1 (job 24404593) found: a fixed plate's force sensor gives impulses that depend on when, within a step, contact
happens (ratios 0.01-25 to the true m*dv); the net contact force tensor reads 0 (contacts are not collected); a nail
on a prismatic joint with joint "friction" slides fully under any push. So run 2 tests:

A. Force gauge plate. The plate sits on a vertical spring + damper (prismatic joint, position drive, stiffness K,
   damping C); the support force K*x + C*v is computed from the joint state at every step, so it does not depend on
   the solver's contact forces. A free box (gravity off) hits it at a known speed. Check: the support impulse
   sum(F)*dt over 0.5 s equals the box's momentum change m*(v_in + v_out) (impulse-momentum for box + plate, which
   start and end at rest). Also reports the peak support force.
B. Nail held by a velocity drive: target velocity 0, large damping, force limit (effort) = F_hold, so the drive acts
   like Coulomb friction (holds up to F_hold, slides above). B1: constant pushes of 0.5-3 x F_hold for 10 steps, then
   none. B2: a 0.5 kg box hits it at 0.2-0.4 m/s: driven depth.
C. (with --contact-collection 1) the fixed plate's net contact force when contacts are collected on the last substep.

    python finetune_velocity/force_eval/validate_measurement.py
    python finetune_velocity/force_eval/validate_measurement.py --substeps 4 --contact-collection 1
"""
# isort: off
from isaacgym import gymapi, gymtorch
import torch
# isort: on

import argparse
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = 0.3  # struck surface height
BOX_HALF = 0.025
GAP = 0.004
MASSES = (0.3, 0.6, 1.2)
SPEEDS = (0.1, 0.2, 0.3, 0.4, 0.6)
GAUGE_M = 0.5  # kg, plate (urdf)
GAUGES = ((900.0, None), (3600.0, None))  # (K N/m, C; None = critical damping 2*sqrt(K*M))
HOLDS = (5.0, 20.0, 80.0)
PUSH_MULT = (0.5, 0.9, 1.1, 1.5, 3.0)
NAIL_BOX_MASS = 0.5
NAIL_SPEEDS = (0.2, 0.3, 0.4)
NAIL_DAMPING = 1.0e4
STEPS = 30
DT = 1.0 / 60.0


def make_sim(substeps: int, contact_collection: int):
    gym = gymapi.acquire_gym()
    sp = gymapi.SimParams()
    sp.dt = DT
    sp.substeps = substeps
    sp.up_axis = gymapi.UP_AXIS_Z
    sp.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
    sp.use_gpu_pipeline = True
    sp.physx.use_gpu = True
    sp.physx.solver_type = 1
    sp.physx.num_position_iterations = 8
    sp.physx.num_velocity_iterations = 0
    sp.physx.num_threads = 6
    sp.physx.contact_offset = 0.002
    sp.physx.rest_offset = 0.0
    sp.physx.bounce_threshold_velocity = 0.2
    sp.physx.max_depenetration_velocity = 1000.0
    sp.physx.default_buffer_size_multiplier = 25.0
    sp.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
    sp.physx.contact_collection = gymapi.ContactCollection(contact_collection)
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, sp)  # graphics device -1: headless (compute nodes have no Vulkan)
    assert sim is not None, "create_sim failed"
    return gym, sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--contact-collection", type=int, default=0, help="0 never (as SimToolReal), 1 last substep")
    args = ap.parse_args()
    gym, sim = make_sim(args.substeps, args.contact_collection)

    def box_asset(half, mass=None, fixed=False):
        o = gymapi.AssetOptions()
        o.fix_base_link = fixed
        o.disable_gravity = True
        if mass is not None:
            o.density = mass / (8 * half[0] * half[1] * half[2])
        return gym.create_box(sim, 2 * half[0], 2 * half[1], 2 * half[2], o)

    def urdf_asset(name):
        o = gymapi.AssetOptions()
        o.fix_base_link = True
        o.disable_gravity = True
        return gym.load_asset(sim, os.path.join(HERE, "assets"), name, o)

    boxes = {m: box_asset((BOX_HALF,) * 3, mass=m) for m in set(MASSES) | {NAIL_BOX_MASS}}
    gauge_asset = urdf_asset("gauge_plate.urdf")
    nail_asset = urdf_asset("nail_test.urdf")
    fixed_plate = box_asset((0.08, 0.08, 0.006), fixed=True)

    cases = []
    for K, C in GAUGES:
        C = 2 * math.sqrt(K * GAUGE_M) if C is None else C
        for m in MASSES:
            for v in SPEEDS:
                cases.append({"kind": "gauge", "K": K, "C": C, "mass": m, "speed": v})
    for h in HOLDS:
        for k in PUSH_MULT:
            cases.append({"kind": "nail_push", "hold": h, "push": k * h})
        for v in NAIL_SPEEDS:
            cases.append({"kind": "nail_hit", "hold": h, "speed": v, "mass": NAIL_BOX_MASS})
    if args.contact_collection:
        for v in SPEEDS:
            cases.append({"kind": "fixed", "mass": 0.6, "speed": v})

    lower, upper = gymapi.Vec3(-0.5, -0.5, 0), gymapi.Vec3(0.5, 0.5, 0.5)
    for i, c in enumerate(cases):
        env = gym.create_env(sim, lower, upper, 8)
        c["env"] = env
        if c["kind"] == "fixed":
            c["fix"] = gym.create_actor(env, fixed_plate, gymapi.Transform(p=gymapi.Vec3(0, 0, TOP - 0.006)), "plate", i, 0)
        else:
            asset = gauge_asset if c["kind"] == "gauge" else nail_asset
            c["fix"] = gym.create_actor(env, asset, gymapi.Transform(p=gymapi.Vec3(0, 0, TOP)), "fixture", i, 0)
            props = gym.get_actor_dof_properties(env, c["fix"])
            props["friction"][0] = 0.0
            if c["kind"] == "gauge":
                props["driveMode"][0] = gymapi.DOF_MODE_POS
                props["stiffness"][0] = c["K"]
                props["damping"][0] = c["C"]
                props["effort"][0] = 1.0e4
            else:  # nail: velocity drive to 0, force-limited to F_hold
                props["driveMode"][0] = gymapi.DOF_MODE_VEL
                props["stiffness"][0] = 0.0
                props["damping"][0] = NAIL_DAMPING
                props["effort"][0] = c["hold"]
            gym.set_actor_dof_properties(env, c["fix"], props)  # drive targets stay at their default 0
        if c["kind"] in ("gauge", "nail_hit", "fixed"):
            pose = gymapi.Transform(p=gymapi.Vec3(0, 0, TOP + BOX_HALF + GAP))
            c["box"] = gym.create_actor(env, boxes[c["mass"]], pose, "box", i, 0)

    gym.prepare_sim(sim)
    root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    rb = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    ncf = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))
    dof = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)
    dev = root.device
    box_ids = []
    for c in cases:
        env = c["env"]
        body = 0 if c["kind"] == "fixed" else 1
        c["fix_rb"] = gym.get_actor_rigid_body_index(env, c["fix"], body, gymapi.DOMAIN_SIM)
        if c["kind"] != "fixed":
            c["dof"] = gym.get_actor_dof_index(env, c["fix"], 0, gymapi.DOMAIN_SIM)
        if "box" in c:
            a = gym.get_actor_index(env, c["box"], gymapi.DOMAIN_SIM)
            c["box_rb"] = gym.get_actor_rigid_body_index(env, c["box"], 0, gymapi.DOMAIN_SIM)
            root[a, 7:13] = 0.0
            root[a, 9] = -c["speed"]
            box_ids.append(a)
    idx = torch.tensor(box_ids, dtype=torch.int32, device=dev)
    gym.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(root), gymtorch.unwrap_tensor(idx), len(box_ids))

    forces = torch.zeros((rb.shape[0], 3), device=dev)
    torques = torch.zeros_like(forces)
    log = [{"q": [], "qd": [], "box_vz": [], "ncf_z": []} for _ in cases]
    for step in range(STEPS):
        forces.zero_()
        for c in cases:
            if c["kind"] == "nail_push" and step < 10:
                forces[c["fix_rb"], 2] = -c["push"]
        gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(forces), gymtorch.unwrap_tensor(torques),
                                           gymapi.ENV_SPACE)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_rigid_body_state_tensor(sim)
        gym.refresh_dof_state_tensor(sim)
        gym.refresh_net_contact_force_tensor(sim)
        for c, L in zip(cases, log):
            if "dof" in c:
                L["q"].append(float(dof[c["dof"], 0]))
                L["qd"].append(float(dof[c["dof"], 1]))
            if "box_rb" in c:
                L["box_vz"].append(float(rb[c["box_rb"], 9]))
            L["ncf_z"].append(float(ncf[c["fix_rb"], 2]))

    out = []
    tag = f"substeps {args.substeps}, contact collection {args.contact_collection}"
    print(f"\n== A. force gauge ({tag}): support impulse sum(K*x + C*v)*dt over {STEPS} steps vs box m*(v_in + v_out)")
    print(f"{'K':>6} {'C':>5} {'mass':>5} {'v':>5} | {'m*dv':>7} {'J gauge':>8} {'ratio':>6} | {'peak F':>7} "
          f"{'at step':>7} | {'max x mm':>8} | box v out")
    for c, L in zip(cases, log):
        if c["kind"] != "gauge":
            continue
        F = [-(c["K"] * x + c["C"] * xd) for x, xd in zip(L["q"], L["qd"])]  # support force on the plate, up > 0
        J = sum(F) * DT
        dp = c["mass"] * (c["speed"] + L["box_vz"][-1])
        k = max(range(STEPS), key=lambda i: F[i])
        print(f"{c['K']:6.0f} {c['C']:5.1f} {c['mass']:5.2f} {c['speed']:5.2f} | {dp:7.4f} {J:8.4f} "
              f"{J / dp if dp else float('nan'):6.3f} | {F[k]:7.2f} {k:7d} | {-1000 * min(L['q']):8.2f} | "
              f"{L['box_vz'][-1]:+.3f}")
        out.append({**{k2: c[k2] for k2 in ("kind", "K", "C", "mass", "speed")}, "m_dv": dp, "J": J, "F": F, "q": L["q"]})
    print("\n== B1. nail (velocity drive, force limit F_hold): push for 10 steps, then none; position mm (0 = start)")
    print(f"{'hold N':>6} {'push N':>7} | {'after 10 steps':>14} {'after 30':>9}")
    for c, L in zip(cases, log):
        if c["kind"] == "nail_push":
            print(f"{c['hold']:6.1f} {c['push']:7.1f} | {1000 * L['q'][9]:14.2f} {1000 * L['q'][-1]:9.2f}")
            out.append({"kind": "nail_push", "hold": c["hold"], "push": c["push"], "q": L["q"]})
    print(f"\n== B2. nail hit by a {NAIL_BOX_MASS} kg box: driven depth (mm)")
    print(f"{'hold N':>6} {'v':>5} | {'depth':>6} | box v out")
    for c, L in zip(cases, log):
        if c["kind"] == "nail_hit":
            print(f"{c['hold']:6.1f} {c['speed']:5.2f} | {-1000 * L['q'][-1]:6.2f} | {L['box_vz'][-1]:+.3f}")
            out.append({"kind": "nail_hit", "hold": c["hold"], "speed": c["speed"], "q": L["q"]})
    if args.contact_collection:
        print("\n== C. fixed plate, net contact force (contacts collected on the last substep): sum(F)*dt vs m*dv")
        for c, L in zip(cases, log):
            if c["kind"] == "fixed":
                dp = c["mass"] * (c["speed"] + L["box_vz"][-1])
                J = abs(sum(L["ncf_z"])) * DT
                print(f"  v {c['speed']:.2f}: m*dv {dp:.4f}  J ncf {J:.4f}  ratio {J / dp if dp else float('nan'):.2f}")
                out.append({"kind": "fixed", "speed": c["speed"], "m_dv": dp, "J_ncf": J, "ncf_z": L["ncf_z"]})
    os.makedirs("logs", exist_ok=True)
    path = f"logs/force_validation2_s{args.substeps}_cc{args.contact_collection}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w") as f:
        json.dump({"substeps": args.substeps, "contact_collection": args.contact_collection, "cases": out}, f)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
