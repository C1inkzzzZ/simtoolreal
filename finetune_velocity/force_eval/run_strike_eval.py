"""Force-task evaluation, step 3: one policy strikes the force gauge or the nail (README section 29).

The environment is built exactly as dextoolbench/eval_isaacgym.py builds it (its `build_overrides`: same table, start
pose, noise and perturbation settings, success rule), with these changes only: several envs, the strike's goals, and
the evaluation task class that adds the fixture under the contact point P. The policy starts as there: one zero-action
step, the policy's reset, another zero-action step.

Every env runs one episode: the DexToolBench hammer starts on the table (swing_down start pose), the policy grasps it,
lifts it (first goal: DexToolBench swing_down's own first goal), follows approach goals that keep the hammer >= 5 cm
above the fixture (strike.approach_goals) to the strike's top pose straight above P, and strikes the fixture at the
commanded speed v*. All envs in one run use the same v*; run once per v*.

  pose policies (task SimToolReal, the released model): the strike as fixed pose goals (strike.pose_goals),
      --beyond 0.02 puts the last goal 2 cm past the surface
  timed policies (SimToolRealTrajectoryTimed, v4 / v4.1): the strike as the time-indexed reference with velocities

Per env (logs to <out>/<name>.json; strike_eval_lib.env_metrics): lifted, reached the top pose (the strike started),
the first contact after that, contact before it, drops. The strike from the hammer's motion: the face's normal speed
just before contact (finite difference of the face position), the share of the approach's peak speed kept at contact
(a strike keeps it, a placed hammer does not), the momentum. Contact is seen from the hammer's collision mesh reaching
the fixture's top, or the fixture moving. Gauge: impulse over 50 / 100 / 300 ms and the push 100-200 ms after contact;
nail (hold 20 N): depth at 50 ms, 100 ms, 0.5 s. The fixture and face traces
around the contact are stored too. Tables and scores: summarize_strike_eval.py.

    python finetune_velocity/force_eval/run_strike_eval.py --name released_mallet_hammer_gauge_v0.3 --policy released \
        --config pretrained_policy/config.yaml --checkpoint pretrained_policy/model.pth --hammer mallet_hammer \
        --fixture gauge --speed 0.3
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
from dextoolbench.eval_isaacgym import TABLE_URDF, _parse_overrides, build_overrides

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strike as st  # noqa: E402
from strike_eval_lib import DT, build_goals, env_metrics, mean_of, timed_reference  # noqa: E402

Z_OFFSET = 0.03  # dextoolbench/eval_isaacgym.py's default: the start pose is raised 3 cm above the table
EVAL_TASK = {"SimToolReal": "SimToolRealStrikeEval", "SimToolRealTrajectoryTimed": "SimToolRealTrajectoryTimedStrikeEval"}
GAUGE_M = 0.5
METRIC_KEYS = ("goals_reached", "min_kp_dist_lift", "max_obj_z", "min_dist_to_top", "time_to_contact", "contact_speed",
               "contact_speed_state", "approach_peak_speed", "speed_kept", "momentum", "face_offset_xy",
               "contact_tilt_deg", "J50", "J100", "J300", "push_force", "peak_force",
               "nail_depth_50", "nail_depth_100", "nail_depth", "drop_after_contact_s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--policy", default=None, help="policy name for the summary (default: the first part of --name)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hammer", default="mallet_hammer", choices=list(st.HAMMERS))
    ap.add_argument("--fixture", default="gauge", choices=["gauge", "nail"])
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--beyond", type=float, default=0.0, help="pose policies: last goal this far past the surface")
    ap.add_argument("--hold", type=float, default=20.0,
                    help="nail hold force (N) (README sections 29.4-29.5)")
    ap.add_argument("--K", type=float, default=900.0, help="gauge stiffness (N/m)")
    ap.add_argument("--rise", type=float, default=0.10, help="approach height above the lift and top poses (m)")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", default="evals/strike")
    ap.add_argument("--extra", nargs="*", default=[], help="more key=value config overrides (values parsed as YAML)")
    ap.add_argument("--goals", default="strike", choices=["strike", "dtb"],
                    help="check: 'dtb' gives DexToolBench swing_down's own goals instead of the strike")
    ap.add_argument("--plain-env", action="store_true",
                    help="check: the policy's own task class, without the fixture (DexToolBench's environment)")
    ap.add_argument("--zero-steps", type=int, default=2,
                    help="zero-action steps before the policy starts; the policy is reset after the first "
                         "(dextoolbench/eval_isaacgym.py: 2)")
    ap.add_argument("--trace", default=None,
                    help="check: write env 0's per-step obs, actions, success count, keypoint distance and object pose")
    ap.add_argument("--record", default=None,
                    help="video: write the pose of every rigid body of the first --record-envs envs at every control "
                         "step to this .npz (render offline with render_strike_video.py; README section 34)")
    ap.add_argument("--record-envs", type=int, default=8)
    args = ap.parse_args()
    device = "cuda"
    policy_name = args.policy or args.name.split("_")[0]

    hm = st.HAMMERS[args.hammer]
    tr = st.make_strike(args.hammer, v_star=args.speed)
    P = tr["contact"]
    demo = json.loads((st.REPO / "dextoolbench/trajectories/hammer" / args.hammer / "swing_down.json").read_text())
    start_pose = list(demo["start_pose"])
    start_pose[2] += Z_OFFSET

    cfg = read_cfg_omegaconf(config_path=args.config, device=device)
    cfg = merge_cfg_with_default_config(cfg)
    base_task = cfg.task_name
    assert base_task in EVAL_TASK, f"no strike evaluation for task {base_task}"
    kind = "pose" if base_task == "SimToolReal" else "timed"
    OmegaConf.set_struct(cfg, False)
    C = 2 * math.sqrt(args.K * GAUGE_M)
    strike_cfg = {"fixture": args.fixture, "contact": P.tolist(), "K": args.K, "C": C, "hold": args.hold,
                  "head_offset": [hm.head_x, 0.0, 0.0]}
    if kind == "timed" and args.goals == "dtb" and not args.plain_env:
        raise SystemExit("DexToolBench goals with a timed policy: use --plain-env (the evaluation class needs a strike)")
    goals, idx_top = build_goals(kind, args.hammer, tr, demo, args.goals, args.beyond, args.rise)
    if kind == "timed" and args.goals == "strike":
        strike_cfg["ref"] = timed_reference(tr)
    cfg.task.env.strikeEval = strike_cfg
    if not args.plain_env:
        cfg.task_name = EVAL_TASK[base_task]
        cfg.task.name = EVAL_TASK[base_task]

    overrides = build_overrides(object_name=args.hammer, goals=goals.tolist(), start_pose=start_pose,
                                table_urdf=TABLE_URDF)
    overrides["task.env.numEnvs"] = args.envs
    if kind == "timed":  # the arm speed and tolerances v4 / v4.1 end training with
        overrides["task.env.trajectory.curriculum.fixedLevel"] = 1.0
    overrides.update(_parse_overrides(args.extra))
    env = create_env_from_cfg(cfg=cfg, headless=True, overrides=overrides)

    # as dextoolbench/eval_isaacgym.py: EvalRunner.__init__ (env state, policy, a zero step), then _run_episode (policy
    # reset, a zero step, the episode)
    env.set_env_state(torch.load(args.checkpoint)[0]["env_state"])
    policy = RlPlayer(env.num_obs, 29, args.config, args.checkpoint, device, env.num_envs)
    n, T = env.num_envs, int(args.seconds / DT)
    zero = torch.zeros((n, 29), device=device)
    obs = env.step(zero)[0]["obs"]
    policy.reset()
    for _ in range(args.zero_steps - 1):
        obs = env.step(zero)[0]["obs"]
    plain = args.plain_env
    print(f"[strike eval] {kind} policy {policy_name}, env class {type(env).__name__}, {n} envs, {len(goals)} goals "
          f"({args.goals}; top pose = goal {idx_top}), success tolerance {env.success_tolerance} x keypoint scale "
          f"{env.keypoint_scale}, per-goal time limit {env.max_episode_length} steps", flush=True)

    rec = {k: [] for k in ("x", "obj", "succ", "phase", "reset", "palm", "kpd")}
    if args.record:  # which bodies belong to which actor, in env 0 (all envs are built alike)
        g, e0 = env.gym, env.envs[0]
        actors = []
        for a in range(g.get_actor_count(e0)):
            h = g.get_actor_handle(e0, a)
            names = list(g.get_actor_rigid_body_names(e0, h))
            idx = [int(g.get_actor_rigid_body_index(e0, h, b, gymapi.DOMAIN_ENV)) for b in range(len(names))]
            try:
                scale = float(g.get_actor_scale(e0, h))
            except Exception:  # noqa: BLE001  (older Isaac Gym)
                scale = 1.0
            actors.append({"name": g.get_actor_name(e0, h), "bodies": names, "index": idx, "scale": scale})
        n_rec = min(args.record_envs, n)
        poses = []
        print(f"[strike eval] recording {n_rec} envs, rigid body states {tuple(env.rigid_body_states.shape)}; actors: "
              + "; ".join(f"{a['name']} ({len(a['bodies'])} bodies {a['index'][0]}-{a['index'][-1]}, scale "
                          f"{a['scale']:g})" for a in actors), flush=True)
    trace = {"obs": [obs[0].tolist()], "act": [], "successes": [], "kpd": [], "progress": [], "obj": []}
    t0 = time.time()
    for t in range(T):
        act = policy.get_normalized_action(obs, deterministic_actions=True)
        obs = env.step(act)[0]["obs"]
        rec["x"].append(torch.zeros(n, device=device) if plain else env.fixture_state()[:, 0].clone())
        rec["obj"].append(env.object_state[:, :13].clone())
        rec["succ"].append(env.successes.clone())
        rec["phase"].append(env.phase.clone() if kind == "timed" else torch.zeros(n, device=device))
        rec["reset"].append(env.reset_buf.clone())
        rec["palm"].append(env.palm_center_pos.clone())
        rec["kpd"].append(env.keypoints_max_dist_fixed_size.clone())  # to the current goal
        if args.record:
            poses.append(env.rigid_body_states[:n_rec, :, :7].detach().cpu().numpy().astype(np.float32))
        if args.trace:
            trace["act"].append(act[0].tolist())
            trace["obs"].append(obs[0].tolist())
            trace["successes"].append(int(env.successes[0]))
            trace["kpd"].append(float(env.keypoints_max_dist_fixed_size[0]))
            trace["progress"].append(int(env.progress_buf[0]))
            trace["obj"].append(env.object_state[0, :7].tolist())
        if (t + 1) % 300 == 0:
            print(f"[strike eval] step {t + 1}/{T} ({time.time() - t0:.0f} s), goals reached (mean) "
                  f"{rec['succ'][-1].float().clamp(max=len(goals)).mean():.1f} of {len(goals)}", flush=True)
    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        Path(args.trace).write_text(json.dumps(trace))
        print(f"[strike eval] trace of env 0 written to {args.trace}")

    x = torch.stack(rec["x"], 1).cpu().numpy()  # (n, T)
    obj = torch.stack(rec["obj"], 1).cpu().numpy()  # (n, T, 13)
    succ = torch.stack(rec["succ"], 1).cpu().numpy()
    phase = torch.stack(rec["phase"], 1).cpu().numpy()
    reset = torch.stack(rec["reset"], 1).cpu().numpy() > 0
    palm = torch.stack(rec["palm"], 1).cpu().numpy()
    kpd = torch.stack(rec["kpd"], 1).cpu().numpy()

    results = []
    for i in range(n):
        r = {"env": i}
        r.update(env_metrics(kind=kind, fixture=args.fixture, hammer=args.hammer, P=P, idx_top=idx_top,
                             n_goals=len(goals), K=args.K, C=C, x=x[i], obj=obj[i], succ=succ[i], phase=phase[i],
                             reset=reset[i], kpd=kpd[i], palm=palm[i], top_pos=tr["obj_pos"][0]))
        results.append(r)

    summary = {"name": args.name, "policy": policy_name, "kind": kind, "hammer": args.hammer, "fixture": args.fixture,
               "speed": args.speed, "beyond": args.beyond, "hold": args.hold, "K": args.K, "C": C,
               "contact_point": P.tolist(), "envs": n, "goals": args.goals, "num_goals": len(goals),
               "idx_top": idx_top, "env_class": type(env).__name__, "plain_env": plain, "seconds": args.seconds,
               "per_goal_time_limit": int(env.max_episode_length)}
    for key in ("lifted", "started", "contact", "dropped", "early_contact", "episode_reset"):
        summary[key] = mean_of(results, key)[0]
    for key in METRIC_KEYS:
        summary[key] = mean_of(results, key)
    if kind == "timed" and "ref" in strike_cfg:
        summary["reference_contact_time"] = strike_cfg["ref"]["contact_time"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"summary": summary, "envs": results}, indent=1))
    if args.record:
        meta = {"summary": summary, "envs": results[:n_rec], "actors": actors, "dt": DT,
                "robot_urdf": str(getattr(env, "_robot_urdf_path", "")),
                "object_urdf": [str(f) for f in getattr(env, "object_asset_files", [])],
                "object_scale": [float(np.asarray(s).reshape(-1)[0]) for s in getattr(env, "object_asset_scales", [])],
                "table_urdf": TABLE_URDF, "fixture": args.fixture, "contact_point": P.tolist(),
                "ref_head": np.asarray(tr["head"]).tolist(), "ref_hit_idx": int(tr["hit_idx"])}
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.record, poses=np.stack(poses, 0), meta=json.dumps(meta, default=float))
        print(f"[strike eval] recorded {len(poses)} steps x {n_rec} envs x {poses[0].shape[1]} bodies to {args.record}")

    print(f"\n== {args.name}: {kind} policy {policy_name}, {args.hammer}, {args.fixture}, v* {args.speed} m/s, {n} envs, "
          f"{type(env).__name__}")
    print(f"  goals reached {summary['goals_reached'][0]:.1f} of {len(goals)} ({args.goals} goals), lifted "
          f"{summary['lifted']:.2f}, episode reset within the run {summary['episode_reset']:.2f}")
    if idx_top is not None:
        print(f"  reached the top pose {summary['started']:.2f}, contact {summary['contact']:.2f}, contact before the "
              f"strike {summary['early_contact']:.2f}, dropped after the start {summary['dropped']:.2f}")
    ft = [r["first_touch"] for r in results if "first_touch" in r]
    if ft:
        med = {k: np.round(np.median([f[k] for f in ft], axis=0), 3).tolist() for k in ("step", "obj", "face", "palm")}
        print(f"  first contacts of all ({len(ft)} envs), medians: step {med['step']}, hammer {med['obj']}, "
              f"face {med['face']}, palm {med['palm']}  (contact point {np.round(P, 3).tolist()})")
    for key in METRIC_KEYS:
        m, s, k = summary[key]
        if k:
            print(f"  {key:20s} {m:8.4f} +- {s:.4f}  (n {k})")
    print(f"wrote {out / (args.name + '.json')}")


if __name__ == "__main__":
    main()
