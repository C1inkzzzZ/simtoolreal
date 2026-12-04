"""Force-task evaluation, step 3: one policy strikes the force gauge or the nail (README section 29).

Every env runs one episode: the DexToolBench hammer starts on the table (swing_down start pose, as DexToolBench), the
policy grasps it and lifts it (first goal: DexToolBench swing_down's own first goal, a lifted pose the policies reach
there; it keeps the hammer above the fixture), brings it to the strike's top pose and strikes the fixture under the contact point P at
the commanded speed v*. All envs in one run use the same v*; run once per v*.

  pose policies (task SimToolReal, the released model): the strike as fixed pose goals (strike.pose_goals),
      --beyond 0.02 puts the last goal 2 cm past the surface
  timed policies (SimToolRealTrajectoryTimed, v4 / v4.1): the strike as the time-indexed reference with velocities

Per env (logs to <out>/<name>.json): did it reach the top pose (start the strike), the first contact after that, the
face position there (offset from P), the face's normal speed just before it, the gauge impulse over 50 / 100 / 300 ms
from contact (J = -K*sum(x)*dt - C*(x_end - x_start), section 29.1), the peak gauge force within 100 ms, the
sustained push 0.2-0.5 s after contact, the nail's driven depth, drops. Success against a target impulse is scored
afterwards over all runs (summarize_strike_eval.py), once the impulse-speed curve is fitted (section 29).

    python finetune_velocity/force_eval/run_strike_eval.py --name released_gauge_v0.3 --config pretrained_policy/config.yaml \
        --checkpoint pretrained_policy/model.pth --hammer mallet_hammer --fixture gauge --speed 0.3
"""
# isort: off
from isaacgym import gymapi  # noqa: F401  (must precede torch)
from deployment.isaac.isaac_env import create_env_from_cfg, merge_cfg_with_default_config
import torch
# isort: on

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from deployment.rl_player import RlPlayer
from deployment.rl_player_utils import read_cfg_omegaconf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strike as st  # noqa: E402

TABLE_Z = 0.38  # as DexToolBench
TABLE_TOP = TABLE_Z + 0.15
EVAL_TASK = {"SimToolReal": "SimToolRealStrikeEval", "SimToolRealTrajectoryTimed": "SimToolRealTrajectoryTimedStrikeEval"}
GAUGE_M = 0.5
DT = 1.0 / 60.0
WINDOWS = {"J50": 3, "J100": 6, "J300": 18}


def timed_reference(tr: dict) -> dict:
    """The swing of a strike trace as a timed-task block: the start (top pose, at rest) and one waypoint per control
    step after it until the reference comes to rest below the surface."""
    first = int(np.argmax(tr["phase"] != "hold"))
    last = int(np.where((tr["phase"] == "swing") | (tr["phase"] == "through"))[0][-1])
    idx = np.arange(first + 1, last + 1)
    head = tr["head"][idx]
    s = np.cumsum(np.linalg.norm(np.diff(np.concatenate([tr["head"][first:first + 1], head]), axis=0), axis=1))
    vel = tr["head_vel"][idx]
    vel[-1] = 0.0  # the end stop is at rest
    tan = np.where(np.linalg.norm(vel, axis=1, keepdims=True) > 1e-6, vel, np.array([0.0, 0.0, -1.0]))
    tan = tan / np.linalg.norm(tan, axis=1, keepdims=True)
    return {"start_pos": tr["obj_pos"][first].tolist(), "start_quat": tr["obj_quat"][first].tolist(),
            "wp_pos": tr["obj_pos"][idx].tolist(), "wp_quat": tr["obj_quat"][idx].tolist(), "wp_vel": vel.tolist(),
            "wp_tan": tan.tolist(), "wp_head": head.tolist(), "wp_s": s.tolist(),
            "wp_time": ((idx - first) * tr["dt"]).tolist(), "contact_time": float(tr["hit_idx"] - first) * tr["dt"]}


def first_episode_end(prog: np.ndarray, successes: np.ndarray) -> int:
    """Number of recorded steps in the first episode. The env sets progress_buf to 0 at every reached goal (a per-goal
    timeout, SimToolReal._compute_resets) and at an episode reset; only the latter also resets the success count
    (successes drop, or stay at 0). So a progress drop without a new success ends the episode."""
    drop = (np.diff(prog) < 0) & (np.diff(successes) <= 0)
    k = np.where(drop)[0]
    return int(k[0]) + 1 if len(k) else len(prog)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hammer", default="mallet_hammer", choices=list(st.HAMMERS))
    ap.add_argument("--fixture", default="gauge", choices=["gauge", "nail"])
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--beyond", type=float, default=0.0, help="pose policies: last goal this far past the surface")
    ap.add_argument("--hold", type=float, default=2.0, help="nail hold force (N)")
    ap.add_argument("--K", type=float, default=900.0, help="gauge stiffness (N/m)")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", default="evals/strike")
    ap.add_argument("--extra", nargs="*", default=[], help="more key=value config overrides")
    ap.add_argument("--fixture-away", action="store_true",
                    help="diagnostic: put the fixture 1 m below the floor, out of reach (no contact can happen)")
    ap.add_argument("--goals", default="strike", choices=["strike", "dtb"],
                    help="diagnostic: 'dtb' gives DexToolBench swing_down's own goals instead of the strike")
    ap.add_argument("--plain-env", action="store_true",
                    help="diagnostic: the policy's own task class, without the evaluation env (no fixture)")
    ap.add_argument("--zero-steps", type=int, default=1,
                    help="zero-action steps before the policy starts (dextoolbench/eval_isaacgym.py does 2 before its first episode)")
    ap.add_argument("--trace", default=None,
                    help="diagnostic: write env 0's per-step obs, actions, success count, keypoint distance and object pose here")
    args = ap.parse_args()
    device = "cuda"

    hm = st.HAMMERS[args.hammer]
    tr = st.make_strike(args.hammer, v_star=args.speed)
    P = tr["contact"]
    start_pose = json.loads((st.REPO / "dextoolbench/trajectories/hammer" / args.hammer / "swing_down.json")
                            .read_text())["start_pose"]
    start_pose[2] += 0.03  # DexToolBench's z_offset

    cfg = read_cfg_omegaconf(config_path=args.config, device=device)
    cfg = merge_cfg_with_default_config(cfg)
    base_task = cfg.task_name
    assert base_task in EVAL_TASK, f"no strike evaluation for task {base_task}"
    kind = "pose" if base_task == "SimToolReal" else "timed"
    OmegaConf.set_struct(cfg, False)
    C = 2 * math.sqrt(args.K * GAUGE_M)
    fixture_pos = P + np.array([0.0, 0.0, -1.6]) if args.fixture_away else P
    strike_cfg = {"fixture": args.fixture, "contact": fixture_pos.tolist(), "K": args.K, "C": C, "hold": args.hold,
                  "head_offset": [hm.head_x, 0.0, 0.0]}
    demo = json.loads((st.REPO / "dextoolbench/trajectories/hammer" / args.hammer / "swing_down.json").read_text())
    lift = np.array(demo["goals"][0], float)  # DexToolBench's first goal of this hammer: lifted off the table
    if args.goals == "dtb":
        goals = np.array(demo["goals"], float)
    elif kind == "pose":
        goals = np.concatenate([lift[None], st.pose_goals(tr, beyond=args.beyond)])
    else:
        strike_cfg["ref"] = timed_reference(tr)
        goals = np.concatenate([lift[None], st.pose_goals(tr)[:1]])  # the lift pose, then the block's set pose
    cfg.task.env.strikeEval = strike_cfg
    if not args.plain_env:
        cfg.task_name = EVAL_TASK[base_task]
        cfg.task.name = EVAL_TASK[base_task]

    overrides = {
        "task.env.resetPositionNoiseX": 0.0, "task.env.resetPositionNoiseY": 0.0, "task.env.resetPositionNoiseZ": 0.0,
        "task.env.randomizeObjectRotation": False, "task.env.resetDofPosRandomIntervalFingers": 0.0,
        "task.env.resetDofPosRandomIntervalArm": 0.0, "task.env.resetDofVelRandomInterval": 0.0,
        "task.env.tableResetZRange": 0.0, "task.env.objectName": args.hammer, "task.env.numEnvs": args.envs,
        "task.env.envSpacing": 1.2, "task.env.capture_video": False, "task.env.enableCameraSensors": False,
        "task.env.useFixedGoalStates": True, "task.env.fixedGoalStates": goals.tolist(),
        "task.env.useActionDelay": False, "task.env.useObsDelay": False, "task.env.useObjectStateDelayNoise": False,
        "task.env.objectScaleNoiseMultiplierRange": [1.0, 1.0],
        "task.env.resetWhenDropped": False, "task.env.armMovingAverage": 0.1, "task.env.evalSuccessTolerance": 0.01,
        "task.env.successSteps": 1, "task.env.fixedSizeKeypointReward": True,
        "task.env.asset.table": "urdf/table_narrow.urdf", "task.env.tableResetZ": TABLE_Z,
        "task.env.useFixedInitObjectPose": True, "task.env.objectStartPose": start_pose,
        "task.env.startArmHigher": True, "task.env.forceScale": 0.0, "task.env.torqueScale": 0.0,
        "task.env.linVelImpulseScale": 0.0, "task.env.angVelImpulseScale": 0.0,
        "task.env.episodeLength": int(args.seconds / DT) + 10,
    }
    if kind == "timed":
        overrides["task.env.trajectory.curriculum.fixedLevel"] = 1.0
    for item in args.extra:
        k, v = item.split("=", 1)
        overrides[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false", "null") else v
    env = create_env_from_cfg(cfg=cfg, headless=True, overrides=overrides)

    env.set_env_state(torch.load(args.checkpoint)[0]["env_state"])
    policy = RlPlayer(env.num_obs, 29, args.config, args.checkpoint, device, env.num_envs)

    n, T = env.num_envs, int(args.seconds / DT)
    for _ in range(args.zero_steps):
        obs = env.step(torch.zeros((n, 29), device=device))[0]["obs"]
    trace = {"obs": [obs[0].tolist()], "act": [], "successes": [], "kpd": [], "progress": [], "obj": []}
    rec = {k: [] for k in ("x", "obj", "started", "lifted", "progress", "palm", "kpd", "goal_i")}
    print(f"[strike eval] success tolerance {env.success_tolerance} (x keypoint scale {env.keypoint_scale}), "
          f"goals {len(goals)} ({args.goals}), env class {type(env).__name__}, envs {n}, "
          f"episode length {env.max_episode_length}", flush=True)
    t0 = time.time()
    for t in range(T):
        act = policy.get_normalized_action(obs, deterministic_actions=True)
        obs = env.step(act)[0]["obs"]
        if args.trace:
            trace["act"].append(act[0].tolist())
            trace["obs"].append(obs[0].tolist())
            trace["successes"].append(int(env.successes[0]))
            trace["kpd"].append(float(env.keypoints_max_dist_fixed_size[0]))
            trace["progress"].append(int(env.progress_buf[0]))
            trace["obj"].append(env.object_state[0, :7].tolist())
        rec["x"].append(torch.zeros(n, device=device) if args.plain_env else env.fixture_state()[:, 0].clone())
        rec["obj"].append(env.object_state[:, :13].clone())
        if kind == "timed":
            rec["started"].append((env.phase == 2) | (env.phase == 3))  # MOVE or END: the strike has started
            rec["lifted"].append(env.phase != 0)  # past the lift goal (PLAIN)
        else:
            rec["started"].append(env.successes >= 2)  # the lift and the top pose were reached
            rec["lifted"].append(env.successes >= 1)
        rec["palm"].append(env.palm_center_pos.clone())
        rec["kpd"].append(env.keypoints_max_dist_fixed_size.clone())  # to the current goal
        rec["goal_i"].append(env.successes.clone())
        rec["progress"].append(env.progress_buf.clone())
        if (t + 1) % 300 == 0:
            print(f"[strike eval] step {t + 1}/{T} ({time.time() - t0:.0f} s), started "
                  f"{rec['started'][-1].float().mean():.2f}, goals reached (mean) "
                  f"{rec['goal_i'][-1].float().mean():.1f}", flush=True)
    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        Path(args.trace).write_text(json.dumps(trace))
        print(f"[strike eval] trace of env 0 written to {args.trace}")
    x = torch.stack(rec["x"], 1).cpu().numpy()  # (n, T)
    obj = torch.stack(rec["obj"], 1).cpu().numpy()  # (n, T, 13)
    started = torch.stack(rec["started"], 1).cpu().numpy()
    lifted = torch.stack(rec["lifted"], 1).cpu().numpy()
    palm = torch.stack(rec["palm"], 1).cpu().numpy()
    kpd = torch.stack(rec["kpd"], 1).cpu().numpy()
    goal_i = torch.stack(rec["goal_i"], 1).cpu().numpy()
    prog = torch.stack(rec["progress"], 1).cpu().numpy()

    face_l = np.asarray(hm.face, float)
    results = []
    for i in range(n):
        r = {"env": i}
        R = np.stack([st.matrix_from_quat(q) for q in obj[i, :, 3:7]])
        rf = R @ face_l
        face = obj[i, :, :3] + rf
        vface = obj[i, :, 7:10] + np.cross(obj[i, :, 10:13], rf)
        t_end = first_episode_end(prog[i], goal_i[i])  # only the first episode
        s_idx = np.where(started[i, :t_end])[0]
        r["started"] = bool(len(s_idx))
        r["lifted"] = bool(lifted[i, :t_end].any())
        r["max_obj_z"] = float(obj[i, :t_end, 2].max())
        top = tr["obj_pos"][0]
        r["min_dist_to_top"] = float(np.linalg.norm(obj[i, :t_end, :3] - top, axis=1).min())
        g0 = goal_i[i, :t_end] == 0
        r["min_kp_dist_lift"] = float(kpd[i, :t_end][g0].min()) if g0.any() else None  # to the first goal
        r["final_kp_dist"] = float(kpd[i, t_end - 1])
        r["goals_reached"] = int(goal_i[i, t_end - 1])
        r["dropped"] = bool((obj[i, :t_end, 2] < TABLE_TOP + 0.03).any() and len(s_idx)
                            and (obj[i, s_idx[0]:t_end, 2] < TABLE_TOP + 0.03).any())
        horiz = np.linalg.norm(face[:, :2] - P[:2], axis=1)
        if args.fixture == "gauge":
            touch = x[i] < -2e-4
        else:
            touch = (x[i] < -2e-4) | ((face[:, 2] <= P[2] + 0.003) & (horiz < 0.02))
        r["early_contact"] = bool(touch[:s_idx[0]].any()) if len(s_idx) else bool(touch[:t_end].any())
        first_touch = np.where(touch[:t_end])[0]
        if len(first_touch):  # where things were at the first contact of all (diagnostics)
            k = int(first_touch[0])
            r["first_touch"] = {"step": k, "obj": obj[i, k, :3].tolist(), "face": face[k].tolist(),
                                "palm": palm[i, k].tolist(), "x_mm": float(1000 * x[i, k])}
        c_idx = [k for k in np.where(touch[:t_end])[0] if len(s_idx) and k >= s_idx[0]]
        r["contact"] = bool(len(c_idx))
        if r["started"]:
            r["start_step"] = int(s_idx[0])
        if c_idx:
            c = int(c_idx[0])
            r["contact_step"] = c
            r["time_to_contact"] = (c - s_idx[0]) * DT
            r["face_offset_xy"] = float(horiz[c])
            r["face_height_at_contact"] = float(face[c, 2] - P[2])
            r["contact_speed"] = float(-vface[max(c - 1, 0), 2])
            r["contact_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-(R[c] @ np.asarray(hm.face_normal))[2], -1, 1))))
            for key, w in WINDOWS.items():
                a, b = max(c - 1, 0), min(c + w, T - 1)
                r[key] = float(-args.K * x[i, a:b + 1].sum() * DT - C * (x[i, b] - x[i, a]))
            r["peak_force"] = float(args.K * max(0.0, -x[i, c:c + 7].min()))
            push = x[i, c + 12:c + 31]
            r["push_force"] = float(args.K * -push.mean()) if len(push) else None
            r["nail_depth"] = float(-x[i, min(c + 30, T - 1)]) if args.fixture == "nail" else None
        results.append(r)

    def mean(key, sel=None):
        v = [r[key] for r in results if key in r and r[key] is not None and (sel is None or sel(r))]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)

    summary = {"name": args.name, "kind": kind, "hammer": args.hammer, "fixture": args.fixture, "speed": args.speed,
               "beyond": args.beyond, "hold": args.hold, "K": args.K, "C": C, "contact_point": P.tolist(),
               "envs": n, "lifted": mean("lifted")[0], "started": mean("started")[0], "contact": mean("contact")[0],
               "dropped": mean("dropped")[0], "early_contact": mean("early_contact")[0]}
    for key in ("contact_speed", "face_offset_xy", "time_to_contact", "J50", "J100", "J300", "peak_force",
                "push_force", "nail_depth", "contact_tilt_deg"):
        summary[key] = mean(key)
    for key in ("max_obj_z", "min_dist_to_top", "min_kp_dist_lift", "final_kp_dist", "goals_reached"):
        summary[key] = mean(key)
    summary.update(goals=args.goals, env_class=type(env).__name__, num_goals=len(goals),
                   episode_length=int(env.max_episode_length))
    if kind == "timed":
        summary["reference_contact_time"] = strike_cfg["ref"]["contact_time"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"summary": summary, "envs": results}, indent=1))
    print(f"\n== {args.name}: {kind} policy, {args.hammer}, {args.fixture}, v* {args.speed} m/s, {n} envs")
    print(f"  goals reached {summary['goals_reached'][0]:.1f} of {len(goals)} ({args.goals} goals, "
          f"{type(env).__name__})")
    print(f"  lifted {summary['lifted']:.2f}, started the strike {summary['started']:.2f}, contact {summary['contact']:.2f}, "
          f"dropped {summary['dropped']:.2f}, contact before the strike {summary['early_contact']:.2f}")
    ft = [r["first_touch"] for r in results if "first_touch" in r]
    if ft:
        med = {k: np.round(np.median([f[k] for f in ft], axis=0), 3).tolist() for k in ("step", "obj", "face", "palm")}
        print(f"  first contacts of all ({len(ft)} envs), medians: step {med['step']}, hammer {med['obj']}, "
              f"face {med['face']}, palm {med['palm']}  (contact point {np.round(P, 3).tolist()})")
    for key in ("max_obj_z", "min_dist_to_top", "min_kp_dist_lift", "final_kp_dist", "goals_reached", "contact_speed", "face_offset_xy", "time_to_contact", "J50", "J100",
                "J300", "peak_force", "push_force", "nail_depth", "contact_tilt_deg"):
        m, s, k = summary[key]
        if k:
            print(f"  {key:16s} {m:8.4f} +- {s:.4f}  (n {k})")
    print(f"wrote {out / (args.name + '.json')}")


if __name__ == "__main__":
    main()
