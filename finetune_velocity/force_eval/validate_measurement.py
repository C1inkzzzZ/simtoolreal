"""Force-task evaluation, step 1: check what Isaac Gym's contact-force readings mean (README section 29).

No robot. Same physics settings as SimToolReal (60 Hz, 2 substeps, TGS, 8 position iterations). Two experiments, one
env per case, run together:

A. Plate impulse. A fixed plate (a box with a force sensor, set up like the table's `withTableForceSensor`) and a free
   box (gravity off) moving down onto it at a known speed. Compares the plate's impulse, summed from the per-step
   force readings, with the box's momentum change m * dv; also sums the net contact force tensor. The ratio shows
   whether a reading is the step's mean force (ratio 1) or something else (e.g. only the last substep's).
B. Nail hold. A nail on a vertical prismatic joint with joint friction F_hold. B1: a constant downward force on the
   nail (multiples of F_hold) for 10 steps, then none: does it move only above F_hold, and stay put afterwards
   (like a nail)? B2: a free box (0.5 kg) hits the nail head at known speeds: driven depth per F_hold.

    python finetune_velocity/force_eval/validate_measurement.py            # prints tables, writes JSON to logs/
    python finetune_velocity/force_eval/validate_measurement.py --substeps 4
"""
# isort: off
from isaacgym import gymapi, gymtorch
import torch
# isort: on

import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLATE_HALF = (0.08, 0.08, 0.006)
PLATE_TOP = 0.3
BOX_HALF = 0.025
GAP = 0.004  # m between the box and the surface at the start (the box crosses it in < 1 step at 0.2 m/s and above)
MASSES = (0.3, 0.6, 1.2)
SPEEDS = (0.1, 0.2, 0.3, 0.4, 0.6)
HOLDS = (5.0, 20.0, 80.0)  # N, nail joint friction
PUSH_MULT = (0.5, 0.9, 1.1, 1.5, 3.0)
NAIL_BOX_MASS = 0.5
NAIL_SPEEDS = (0.2, 0.3, 0.4)
STEPS = 30


def make_sim(substeps: int):
    gym = gymapi.acquire_gym()
    sp = gymapi.SimParams()
    sp.dt = 1.0 / 60.0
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
    sp.physx.contact_collection = gymapi.ContactCollection(0)  # as SimToolReal
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, sp)  # graphics device -1: headless (compute nodes have no Vulkan)
    assert sim is not None, "create_sim failed"
    return gym, sim


def box_asset(gym, sim, half, mass=None, fixed=False, no_gravity=True):
    o = gymapi.AssetOptions()
    o.fix_base_link = fixed
    o.disable_gravity = no_gravity
    if mass is not None:
        o.density = mass / (8 * half[0] * half[1] * half[2])
    return gym.create_box(sim, 2 * half[0], 2 * half[1], 2 * half[2], o)


def sensor_props():
    p = gymapi.ForceSensorProperties()
    p.enable_constraint_solver_forces = True
    p.enable_forward_dynamics_forces = False
    p.use_world_frame = True
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substeps", type=int, default=2)
    args = ap.parse_args()
    gym, sim = make_sim(args.substeps)
    dt = 1.0 / 60.0

    plate_asset = box_asset(gym, sim, PLATE_HALF, fixed=True)
    plate_sensor = gym.create_asset_force_sensor(plate_asset, 0, gymapi.Transform(), sensor_props())
    assert plate_sensor != -1
    boxes = {m: box_asset(gym, sim, (BOX_HALF,) * 3, mass=m) for m in set(MASSES) | {NAIL_BOX_MASS}}
    o = gymapi.AssetOptions()
    o.fix_base_link = True
    o.disable_gravity = True
    nail_asset = gym.load_asset(sim, os.path.join(HERE, "assets"), "nail_test.urdf", o)
    nail_sensor = gym.create_asset_force_sensor(nail_asset, 1, gymapi.Transform(), sensor_props())
    assert nail_sensor != -1

    cases = []  # dicts: kind, params, handles
    spacing = 0.5
    lower, upper = gymapi.Vec3(-spacing, -spacing, 0), gymapi.Vec3(spacing, spacing, spacing)
    for m in MASSES:
        for v in SPEEDS:
            cases.append({"kind": "plate", "mass": m, "speed": v})
    for h in HOLDS:
        for k in PUSH_MULT:
            cases.append({"kind": "nail_push", "hold": h, "push": k * h})
        for v in NAIL_SPEEDS:
            cases.append({"kind": "nail_hit", "hold": h, "speed": v, "mass": NAIL_BOX_MASS})

    envs = []
    for i, c in enumerate(cases):
        env = gym.create_env(sim, lower, upper, 8)
        envs.append(env)
        if c["kind"] == "plate":
            pose = gymapi.Transform(p=gymapi.Vec3(0, 0, PLATE_TOP - PLATE_HALF[2]))
            c["fix"] = gym.create_actor(env, plate_asset, pose, "plate", i, 0)
            top = PLATE_TOP
        else:
            pose = gymapi.Transform(p=gymapi.Vec3(0, 0, PLATE_TOP))  # the nail head's top at PLATE_TOP
            c["fix"] = gym.create_actor(env, nail_asset, pose, "nail", i, 0)
            props = gym.get_actor_dof_properties(env, c["fix"])
            props["driveMode"][0] = gymapi.DOF_MODE_NONE
            props["stiffness"][0] = 0.0
            props["damping"][0] = 0.0
            props["friction"][0] = c["hold"]
            gym.set_actor_dof_properties(env, c["fix"], props)
            top = PLATE_TOP
        if c["kind"] in ("plate", "nail_hit"):
            pose = gymapi.Transform(p=gymapi.Vec3(0, 0, top + BOX_HALF + GAP))
            c["box"] = gym.create_actor(env, boxes[c["mass"]], pose, "box", i, 0)
        c["env"] = env

    gym.prepare_sim(sim)
    root = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    rb = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    ncf = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))
    fs = gymtorch.wrap_tensor(gym.acquire_force_sensor_tensor(sim))
    dof = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)

    dev = root.device
    box_ids = []
    for c in cases:
        env = c["env"]
        c["fix_rb"] = gym.get_actor_rigid_body_index(env, c["fix"], 0 if c["kind"] == "plate" else 1, gymapi.DOMAIN_SIM)
        if "box" in c:
            c["box_actor"] = gym.get_actor_index(env, c["box"], gymapi.DOMAIN_SIM)
            c["box_rb"] = gym.get_actor_rigid_body_index(env, c["box"], 0, gymapi.DOMAIN_SIM)
            root[c["box_actor"], 7:13] = 0.0
            root[c["box_actor"], 9] = -c["speed"]
            box_ids.append(c["box_actor"])
        if c["kind"] != "plate":
            c["dof"] = gym.get_actor_dof_index(env, c["fix"], 0, gymapi.DOMAIN_SIM)
    # force sensors are numbered in creation order: one per actor that has one, i.e. one per env here
    for i, c in enumerate(cases):
        c["sensor"] = i
    idx = torch.tensor(box_ids, dtype=torch.int32, device=dev)
    gym.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(root), gymtorch.unwrap_tensor(idx), len(box_ids))

    forces = torch.zeros((rb.shape[0], 3), device=dev)
    torques = torch.zeros_like(forces)
    log = {i: {"fs_z": [], "ncf_z": [], "box_vz": [], "nail_q": []} for i in range(len(cases))}
    for step in range(STEPS):
        forces.zero_()
        for c in cases:
            if c["kind"] == "nail_push" and step < 10:
                forces[c["fix_rb"], 2] = -c["push"]
        gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(forces), gymtorch.unwrap_tensor(torques),
                                           gymapi.ENV_SPACE)
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        for f in (gym.refresh_rigid_body_state_tensor, gym.refresh_net_contact_force_tensor,
                  gym.refresh_force_sensor_tensor, gym.refresh_dof_state_tensor):
            f(sim)
        for i, c in enumerate(cases):
            L = log[i]
            L["fs_z"].append(float(fs[c["sensor"], 2]))
            L["ncf_z"].append(float(ncf[c["fix_rb"], 2]))
            if "box_rb" in c:
                L["box_vz"].append(float(rb[c["box_rb"], 9]))
            if "dof" in c:
                L["nail_q"].append(float(dof[c["dof"], 0]))

    out = []
    print(f"\n== A. plate impulse (substeps {args.substeps}); box momentum change m*dv vs plate impulse "
          f"sum(F)*dt (force sensor / net contact force)")
    print(f"{'mass':>5} {'v':>5} | {'m*dv':>7} | {'J sensor':>8} {'ratio':>6} | {'J ncf':>7} {'ratio':>6} | "
          f"{'steps>0':>7} {'peak F':>7} | box v after | sensor sign")
    for i, c in enumerate(cases):
        if c["kind"] != "plate":
            continue
        L = log[i]
        dp = c["mass"] * (L["box_vz"][-1] - (-c["speed"]))  # upward momentum the plate gave the box
        # magnitudes: the sensor reads the joint's reaction (up) or the contact (down) depending on Isaac Gym's convention
        js = abs(sum(L["fs_z"])) * dt
        jn = abs(sum(L["ncf_z"])) * dt
        nz = sum(1 for x in L["fs_z"] if abs(x) > 1e-6)
        peak = max(abs(x) for x in L["fs_z"])
        print(f"{c['mass']:5.2f} {c['speed']:5.2f} | {dp:7.4f} | {js:8.4f} {js / dp if dp else float('nan'):6.2f} | "
              f"{jn:7.4f} {jn / dp if dp else float('nan'):6.2f} | {nz:7d} {peak:7.2f} | {L['box_vz'][-1]:+11.3f} | "
              f"{'+' if sum(L['fs_z']) > 0 else '-'}")
        out.append({**{k: c[k] for k in ("kind", "mass", "speed")}, "m_dv": dp, "J_sensor": js, "J_ncf": jn,
                    "steps_nonzero": nz, "peak_F": peak, "fs_z": L["fs_z"][:8], "ncf_z": L["ncf_z"][:8],
                    "box_vz": L["box_vz"][:8]})
    print("\n== B1. nail push: constant downward force for 10 steps, then none; nail position (mm, 0 = start)")
    print(f"{'hold N':>6} {'push N':>7} | {'after 10 steps':>14} {'after 30':>9}")
    for i, c in enumerate(cases):
        if c["kind"] != "nail_push":
            continue
        q = log[i]["nail_q"]
        print(f"{c['hold']:6.1f} {c['push']:7.1f} | {1000 * q[9]:14.2f} {1000 * q[-1]:9.2f}")
        out.append({"kind": "nail_push", "hold": c["hold"], "push": c["push"], "nail_q": q})
    print(f"\n== B2. nail hit by a {NAIL_BOX_MASS} kg box: driven depth (mm) and impulse on the nail")
    print(f"{'hold N':>6} {'v':>5} | {'depth':>6} | {'m*dv':>7} {'J sensor':>8}")
    for i, c in enumerate(cases):
        if c["kind"] != "nail_hit":
            continue
        L = log[i]
        dp = c["mass"] * (L["box_vz"][-1] + c["speed"])
        js = abs(sum(L["fs_z"])) * dt
        print(f"{c['hold']:6.1f} {c['speed']:5.2f} | {-1000 * L['nail_q'][-1]:6.2f} | {dp:7.4f} {js:8.4f}")
        out.append({"kind": "nail_hit", "hold": c["hold"], "speed": c["speed"], "depth": -L["nail_q"][-1],
                    "m_dv": dp, "J_sensor": js, "fs_z": L["fs_z"][:8], "nail_q": L["nail_q"]})
    os.makedirs("logs", exist_ok=True)
    path = f"logs/force_validation_substeps{args.substeps}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w") as f:
        json.dump({"substeps": args.substeps, "cases": out}, f, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
