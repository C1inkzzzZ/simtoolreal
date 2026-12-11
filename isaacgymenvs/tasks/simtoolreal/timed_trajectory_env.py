"""SimToolReal with time-indexed trajectory goals (v4). Design and rationale: finetune_velocity/docs/devlog.md section 23.

Same blocks as SimToolRealTrajectory: static blocks, and motion blocks SET (hold) -> moving part -> END (hold), with
chaining, the same sampler, observation slots, windowed head velocity and curriculum class. Only the moving part
changes:

- When a block starts (the tool at rest at the set pose or the previous end stop), a clock starts. The reference (tool
  pose, head position, head velocity) moves along the block's waypoints on the sampler's own schedule
  (`waypoint_times`), whatever the tool does. The goal shown to the policy (official goal observation and keypoint
  distance) is the reference pose at the current time; goal_lookahead / goal_preview show the reference `previewSteps`
  control steps ahead.
- Every moving step pays  wPos * exp(-d / sigmaPos) + wVel * exp(-|v - v_ref| / (sigmaV * max(|v_ref|, vFloor))),
  d the keypoint distance to the reference pose, v the windowed head velocity, v_ref the reference velocity at the
  centre of that window. The official keypoint-progress term is off while moving (the reference moves).
- The moving part ends when the clock reaches the end of the schedule; the goal becomes the end stop (official hold).
  A tool more than abandonDist (keypoint distance) from the reference is "lost": the goal goes to the end stop as
  well, but that end stop cannot be completed before the scheduled end, so being lost never saves time.

Why: with event-driven waypoints (SimToolRealTrajectory), reaching each waypoint sooner brought every later reward
sooner, and the policy learned to rush (v_par 1.43 -> 1.63 in pilot 24319374, devlog section 22). With a clock, the
block takes the same time whatever the tool does, so only following the reference pays.
"""

import math
from typing import Tuple

# isort: off
from isaacgym import gymapi  # noqa: F401  (must precede torch)
import torch
from torch import Tensor
# isort: on

from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
from isaacgymenvs.tasks.simtoolreal.trajectory_env import END, MOVE, PLAIN, SET, SimToolRealTrajectory
from isaacgymenvs.tasks.simtoolreal.trajectory_goals import (
    draw_block_levels, interpolate_reference, phase_window, reference_segment, regression_stats, tracking_kernel,
    velocity_window_centre, waypoint_times, windowed_velocity,
)
from isaacgymenvs.tasks.simtoolreal.velocity_env import SimToolRealVelocity
from isaacgymenvs.tasks.simtoolreal.velocity_goals import ScheduledCurriculum, quat_rotate_xyzw

TT_NAMES = [
    "steps_move", "steps_hold", "steps_wait", "track_succ", "sum_d", "sum_dv", "sum_vpar", "sum_vperp", "sum_lag",
    "sum_lat", "sum_qpos", "sum_qv", "sum_head_speed", "sum_ref_speed", "sv_s", "sv_ss", "sat", "absa", "sum_omega",
    "sum_vperp_tr", "sum_vperp_rot", "rew_track", "rew_omega", "kp_rew_hold", "bonus_hold",
    # cruise-speed check over moving steps at >= 90% of the block's peak speed: x = reference speed, y = head speed along
    # the reference direction; and slow (x < 0.22 m/s) vs fast (x > 0.28 m/s) cruise steps
    "cr_n", "cr_x", "cr_y", "cr_xx", "cr_xy", "cr_yy", "cs_n", "cs_x", "cs_y", "cf_n", "cf_x", "cf_y",
    "blocks_sampled", "blocks_infeasible", "blocks_started", "blocks_chained", "blocks_completed", "blocks_lost",
    "blocks_failed", "static_success", "static_fail",
    # tracking by phase of the reference speed profile (devlog section 24): accelerating (a_ref > 1 m/s^2 along the
    # path), steady (|a_ref| <= 1), decelerating (a_ref < -1): steps, |v - v_ref| (m/s) and lag (m) in each
    "ph_n_acc", "ph_dv_acc", "ph_lag_acc", "ph_n_std", "ph_dv_std", "ph_lag_std", "ph_n_dec", "ph_dv_dec", "ph_lag_dec",
    # per-block difficulty (devlog section 27): sum of the levels of started blocks; hard blocks (level >= hardLevel):
    # started, lost, moving steps, tracking successes, decelerating steps and their |v - v_ref|
    "blk_lv_sum", "blk_hard_started", "hard_lost", "hard_steps", "hard_track", "hard_dec_n", "hard_dec_dv",
    # v4.2 (devlog section 31): moving steps weighted by phaseWeight; settle window (settleSteps after an accelerating
    # or decelerating phase): steps and |v - v_ref|, and the signed speed error (|v| along v_ref - |v_ref|) / |v_ref|
    # after an accelerating phase (> 0: overshoot) and after a decelerating one (> 0: still too fast)
    "w_steps", "st_n", "st_dv", "st_acc_n", "st_acc_err", "st_dec_n", "st_dec_err",
    # v4.3 (devlog section 33): the narrow kernels alone (q_pos / q_v are the mixed ones when wideShare > 0)
    "sum_qpos_n", "sum_qv_n",
]
TT = {k: i for i, k in enumerate(TT_NAMES)}


class SimToolRealTrajectoryTimed(SimToolRealTrajectory):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        tcfg = dict(cfg["env"].get("trajectory", {}) or {})
        tm = dict(tcfg.get("timed", {}) or {})
        # control steps ahead shown by goal_lookahead (first) and goal_preview (the rest)
        self.tm_preview = [int(x) for x in tm.get("previewSteps", [6, 15, 30])]
        self.tm_w_pos = float(tm.get("wPos", 5.0))
        self.tm_w_vel = float(tm.get("wVel", 5.0))
        self.tm_omega_pen = float(tm.get("omegaPenalty", 0.0))
        # v4.2 (devlog section 31): moving steps whose reference accelerates or decelerates (|a_ref| > phaseAccel m/s^2
        # along the path, at the centre of the head-velocity window) and the settleSteps after such a phase pay
        # phaseWeight x the tracking reward. phaseWeight 1: off (v4.1)
        self.tm_phase_w = float(tm.get("phaseWeight", 1.0))
        self.tm_phase_acc = float(tm.get("phaseAccel", 1.0))
        self.tm_settle = int(tm.get("settleSteps", 9))
        # v4.3 (devlog section 33): tracking kernels = (1 - wideShare) x the level's narrow kernel + wideShare x a wide
        # one (sigmaPosWide m, sigmaVWide x max(|v_ref|, vFloor)) that keeps a slope at level 1; 0: narrow only (v4.1).
        # legacyVelCentre: compare the windowed head velocity with v_ref half a step too recently (v3.1-v4.2)
        self.tm_wide_share = float(tm.get("wideShare", 0.0))
        self.tm_sigma_pos_wide = float(tm.get("sigmaPosWide", 0.05))
        self.tm_sigma_v_wide = float(tm.get("sigmaVWide", 0.5))
        self.tm_legacy_centre = bool(tm.get("legacyVelCentre", False))
        self.tm_min_samples = int(tm.get("minSamples", 100000))
        # curriculum ranges of the tracking terms (override the event-driven ones of the same names)
        self.tm_ranges = {dst: tm[src] for src, dst in (("sigmaPos", "sigma_pos"), ("sigmaV", "sigma_v"),
                                                        ("epsKp", "eps_kp"), ("epsV", "eps_v")) if src in tm}
        # Curriculum (devlog section 27). mode "success": VelocityCurriculum on the training tracking success (v4 main
        # run). mode "schedule": the upper limit L_max rises on a schedule with a lost-rate brake (ScheduledCurriculum).
        # mixLevels: each block draws its own level in [0, L_max]; its shape (speeds, abrupt ramps, bends) and its
        # tracking tolerances follow that level. A fixed level (evaluation) turns both off.
        cur = dict(tcfg.get("curriculum", {}) or {})
        fixed = cur.get("fixedLevel", None) is not None
        self.tm_mix = bool(cur.get("mixLevels", False)) and not fixed
        self.tm_level_grid = float(cur.get("levelGrid", 0.1))
        self.tm_hard_level = float(cur.get("hardLevel", 0.6))
        self._tm_sched = None
        if str(cur.get("mode", "success")) == "schedule":
            self._tm_sched = ScheduledCurriculum(
                ramp_steps=int(cur.get("rampSteps", 22400)),
                level=float(cur["fixedLevel"] if fixed else cur.get("initLevel", 0.0)),
                lost_brake=float(cur.get("lostBrake", 0.25)), static_guard=float(cur.get("staticGuard", 0.5)),
                check_every=int(cur.get("checkEvery", 160)), fixed=fixed,
            )
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)
        assert len(self.tm_preview) == 1 + len(self.traj_preview), (
            f"timed.previewSteps {self.tm_preview} must have 1 + len(previewOffsets) = {1 + len(self.traj_preview)} "
            "entries (they fill goal_lookahead and goal_preview)")
        self.traj_ranges.update(self.tm_ranges)
        self._traj_curriculum.min_samples = self.tm_min_samples
        self._vel_apply_level()
        print(f"[trajectory] TIME-INDEXED: preview steps {self.tm_preview}, wPos {self.tm_w_pos}, wVel {self.tm_w_vel}, "
              f"omega penalty {self.tm_omega_pen}, phase weight {self.tm_phase_w} (|a_ref| > {self.tm_phase_acc} m/s^2 "
              f"and {self.tm_settle} settle steps), wide kernel share {self.tm_wide_share} (sigmaPos {self.tm_sigma_pos_wide} m, "
              f"sigmaV {self.tm_sigma_v_wide}), velocity window centre {'legacy' if self.tm_legacy_centre else 'exact'}, "
              f"curriculum min samples {self.tm_min_samples} moving steps, "
              f"ranges {self.tm_ranges}")
        if self._tm_sched is not None:
            sc = self._tm_sched
            print(f"[trajectory] SCHEDULED curriculum: L_max {sc.level:.2f} -> 1 over {sc.ramp_steps} control steps, "
                  f"lost brake {sc.lost_brake}, static guard {sc.static_guard}, check every {sc.check_every} steps; "
                  f"mix levels {self.tm_mix} (grid {self.tm_level_grid}), hard blocks: level >= {self.tm_hard_level}")

    # ------------------------------------------------------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------------------------------------------------------
    def _vel_alloc(self):
        super()._vel_alloc()
        n, dev, K = self.num_envs, self.device, self.traj_fixed["k_max"]
        self.traj_time = torch.zeros(n, K, device=dev)  # scheduled time of each waypoint (s, from the block start)
        self.traj_T = torch.zeros(n, device=dev)  # scheduled end of the moving part (s)
        self.traj_clock = torch.zeros(n, dtype=torch.long, device=dev)  # control steps since the block started
        self.traj_lost = torch.zeros(n, dtype=torch.bool, device=dev)
        self.traj_start_pos = torch.zeros(n, 3, device=dev)  # pose at the block start (reference at t = 0)
        self.traj_start_quat = torch.zeros(n, 4, device=dev)
        self.traj_start_quat[:, 3] = 1.0
        self.traj_start_head = torch.zeros(n, 3, device=dev)
        self._tt = torch.zeros(len(TT_NAMES), device=dev)
        self._tt_block = torch.zeros(4, device=dev)  # tracking successes, scheduled moving steps, static succ, static total
        self._tcr_pool = [0.0] * 6
        self._tcr_last = (0.0, 0.0, 0.0)
        # difficulty level of each env's current block (sets its shape and tracking tolerances)
        self.traj_block_level = torch.full((n,), float(self._traj_curriculum.level), device=dev)
        # control steps since the reference last accelerated / decelerated in this block, and the sign of that phase
        self.traj_since_tr = torch.full((n,), 1 << 20, dtype=torch.long, device=dev)
        self.traj_last_tr = torch.zeros(n, dtype=torch.long, device=dev)

    def _range_at(self, key: str, lv: Tensor) -> Tensor:
        """Per-env value of a (level 0, level 1) range at the per-env levels lv."""
        a, b = self._as_range(self.traj_ranges[key])
        return a + (b - a) * lv

    # ------------------------------------------------------------------------------------------------------------------
    # Reference
    # ------------------------------------------------------------------------------------------------------------------
    def _ref(self, tau: Tensor) -> dict:
        """Reference at time tau (s since the block start), per env: tool pose, head position and velocity, direction of
        motion (unit), and the segment index k (between waypoint k - 1, or the block start, and waypoint k)."""
        k, f, seg_dt = reference_segment(self.traj_time, self.traj_n, tau)
        r = interpolate_reference(k, f, seg_dt, self.traj_start_pos, self.traj_start_quat, self.traj_start_head,
                                  self.traj_pos, self.traj_quat, self.traj_head, self.traj_vel, self.traj_tan)
        # tool origin consistent with the reference head and orientation (head = origin + R r_head)
        r["pos"] = r["head"] - quat_rotate_xyzw(r["quat"], self.head_offset)
        return r

    def _tau(self) -> Tensor:
        return self.traj_clock.float() * self.control_dt

    def _ref_accel(self, tau: Tensor, tan: Tensor) -> Tensor:
        """Acceleration of the reference along `tan` at time tau (central difference over one control step)."""
        dt = self.control_dt
        t0 = (tau - dt).clamp(min=0.0)
        return ((self._ref(tau + dt)["vel"] - self._ref(t0)["vel"]) * tan).sum(-1) / (tau + dt - t0)

    # ------------------------------------------------------------------------------------------------------------------
    # Observations: goal_lookahead / goal_preview = the reference previewSteps ahead; traj_progress = time remaining
    # ------------------------------------------------------------------------------------------------------------------
    def _add_extra_obs(self, obs_dict: dict) -> None:
        SimToolRealVelocity._add_extra_obs(self, obs_dict)  # goal_velocity (v_ref, v_head, difference), velocity_phase
        n = self.num_envs
        per = 3 * self.num_keypoints + 3
        if not self._traj_ready():
            obs_dict["goal_lookahead"] = torch.zeros(n, per, device=self.device)
            obs_dict["goal_preview"] = torch.zeros(n, per * len(self.traj_preview), device=self.device)
            obs_dict["traj_progress"] = torch.zeros(n, 1, device=self.device)
            return
        in_block = (self.phase == SET) | (self.phase == MOVE)
        base = torch.where(self.phase == MOVE, self._tau(), torch.zeros(n, device=self.device))  # SET: from the start
        parts = []
        for steps in self.tm_preview:
            r = self._ref(base + steps * self.control_dt)
            parts.append(self._pose_obs(r["pos"], r["quat"], r["vel"], in_block))
        obs_dict["goal_lookahead"] = parts[0]
        obs_dict["goal_preview"] = (torch.cat(parts[1:], dim=-1) if len(parts) > 1
                                    else torch.zeros(n, 0, device=self.device))
        remaining = ((self.traj_T - self._tau()) / self.traj_T.clamp(min=1e-6)).clamp(0.0, 1.0)
        prog = torch.where(self.phase == SET, torch.ones(n, device=self.device),
                           torch.where(self.phase == MOVE, remaining, torch.zeros(n, device=self.device)))
        obs_dict["traj_progress"] = prog.unsqueeze(-1)

    def _pose_obs(self, pos: Tensor, quat: Tensor, vel: Tensor, in_block: Tensor) -> Tensor:
        """Keypoints of (pos, quat) relative to the object's (12) and vel / obsVelScale (3); outside a block the current
        goal with zero velocity."""
        ib = in_block.unsqueeze(-1)
        pos = torch.where(ib, pos, self.goal_states[:, 0:3])
        quat = torch.where(ib, quat, self.goal_states[:, 3:7])
        vel = torch.where(ib, vel, torch.zeros_like(vel))
        rel = []
        for i in range(self.num_keypoints):
            kp = pos + quat_rotate_xyzw(quat, self.object_keypoint_offsets[:, i] * self.object_scale_noise_multiplier)
            rel.append(self.obj_keypoint_pos[:, i] - kp)
        return torch.cat(rel + [vel / self.vel_obs_scale], dim=-1)

    # ------------------------------------------------------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------------------------------------------------------
    def _sample_blocks(self, sel: Tensor, chained: bool) -> Tensor:
        if self.tm_mix and len(sel) > 0:
            # each block draws its level in [0, L_max]; blocks of one level are sampled together
            lv = draw_block_levels(len(sel), self._traj_curriculum.level, self.device, self.tm_level_grid)
            base, oks = self.traj_params, []
            for v in torch.unique(lv).tolist():
                self.traj_params = self._traj_params_at(v)
                o = SimToolRealTrajectory._sample_blocks(self, sel[lv == v], chained)
                self.traj_block_level[o] = v
                oks.append(o)
            self.traj_params = base
            ok = torch.cat(oks)
        else:
            ok = super()._sample_blocks(sel, chained)
            self.traj_block_level[ok] = self._traj_curriculum.level
        self._tt[TT["blocks_sampled"]] += len(sel)
        self._tt[TT["blocks_infeasible"]] += len(sel) - len(ok)
        if len(ok) == 0:
            return ok
        # the block starts at the current goal pose (the set pose, possibly turned for a downward start, or the end
        # stop of the previous block when chained); the sampler measured its arc lengths from this head position
        self.traj_start_pos[ok] = self.goal_states[ok, 0:3]
        self.traj_start_quat[ok] = self.goal_states[ok, 3:7]
        self.traj_start_head[ok] = self.goal_states[ok, 0:3] + quat_rotate_xyzw(self.goal_states[ok, 3:7],
                                                                                self.head_offset[ok])
        self.traj_time[ok] = waypoint_times(self.traj_s[ok], self.traj_vel[ok], self.traj_n[ok])
        self.traj_T[ok] = self.traj_time[ok, self.traj_n[ok] - 1]
        return ok

    def _start_motion(self, ids: Tensor) -> None:
        """The tool is at rest at the block start: start the clock; the goal is the reference at t = 0."""
        self.traj_clock[ids] = 0
        self.traj_lost[ids] = False
        self.traj_idx[ids] = 0
        self.traj_since_tr[ids] = 1 << 20
        self.traj_last_tr[ids] = 0
        lv = self.traj_block_level[ids]
        self._tt[TT["blk_lv_sum"]] += lv.sum()
        self._tt[TT["blk_hard_started"]] += (lv >= self.tm_hard_level - 1e-6).sum()
        self._set_goal(ids, self.traj_start_pos[ids], self.traj_start_quat[ids], torch.zeros(len(ids), 3,
                                                                                               device=self.device), MOVE)

    def reset_target_pose(self, env_ids: Tensor, reset_buf_idxs=None, tensor_reset=True, is_first_goal=True) -> None:
        plain = (
            not self._traj_ready() or not self.vel_enabled or not tensor_reset or reset_buf_idxs is not None
            or len(env_ids) == 0
        )
        if plain:
            return super().reset_target_pose(env_ids, reset_buf_idxs, tensor_reset=tensor_reset,
                                             is_first_goal=is_first_goal)
        ids = env_ids.long()
        chained = ids[:0]
        if is_first_goal:
            fresh, move_done, set_done = ids, ids[:0], ids[:0]
        else:
            ph = self.phase[ids]
            move_done, set_done = ids[ph == MOVE], ids[ph == SET]
            end_done = ids[ph == END]
            chain_try = end_done[torch.rand(len(end_done), device=self.device) < self.traj_chain_prob]
            if len(chain_try) > 0:
                chained = self._sample_blocks(chain_try, chained=True)
            keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            keep[chained] = False
            fresh = ids[((ph == PLAIN) | (ph == END)) & keep[ids]]
        if len(move_done) > 0:  # end of the schedule, or lost: the end stop (the clock keeps running)
            last = self.traj_n[move_done] - 1
            self.traj_idx[move_done] = last
            self._set_goal(move_done, self.traj_pos[move_done, last], self.traj_quat[move_done, last],
                           torch.zeros(len(move_done), 3, device=self.device), END)
        if len(set_done) > 0:
            self._tt[TT["blocks_started"]] += len(set_done)
            self._start_motion(set_done)
        if len(chained) > 0:
            self._tt[TT["blocks_started"]] += len(chained)
            self._tt[TT["blocks_chained"]] += len(chained)
            self._start_motion(chained)
        if len(fresh) > 0:
            SimToolReal.reset_target_pose(self, fresh, None, tensor_reset=True, is_first_goal=is_first_goal)
            self._set_static(fresh)
            self.phase[fresh] = PLAIN
            if not is_first_goal:
                self._maybe_start_blocks(fresh)

    def reset_idx(self, env_ids: Tensor, reset_buf_idxs=None, episode_reset=True, tensor_reset=True) -> None:
        if self._traj_ready() and len(env_ids) > 0 and tensor_reset:
            ids = env_ids.long()
            ph = self.phase[ids]
            done = self.reset_goal_buf[ids] > 0
            alive = self.progress_buf[ids] > 0
            static_fail = alive & (ph != MOVE) & ~done & (self.successes[ids] < self.max_consecutive_successes)
            block_fail = alive & ((ph == SET) | (ph == MOVE) | ((ph == END) & ~done))
            self._tt[TT["static_fail"]] += static_fail.sum()
            self._tt[TT["blocks_failed"]] += block_fail.sum()
            self._tt_block[3] += static_fail.sum()
            self.traj_lost[ids] = False
            self.traj_clock[ids] = 0
        super().reset_idx(env_ids, reset_buf_idxs, episode_reset=episode_reset, tensor_reset=tensor_reset)

    # ------------------------------------------------------------------------------------------------------------------
    # Reward (SimToolReal.compute_kuka_reward with the changes marked TIMED)
    # ------------------------------------------------------------------------------------------------------------------
    def compute_kuka_reward(self) -> Tuple[Tensor, Tensor]:
        lifting_rew, lift_bonus_rew, lifted_object = self._lifting_reward()
        fingertip_delta_rew, hand_delta_penalty = self._distance_delta_rewards(lifted_object)
        keypoint_rew, keypoint_rew_fixed_size = self._keypoint_reward(lifted_object)
        if self.cfg["env"]["fixedSizeKeypointReward"]:
            keypoint_rew = keypoint_rew_fixed_size
        keypoint_success_tolerance = self.success_tolerance * self.keypoint_scale
        kp_dist = (
            self.keypoints_max_dist_fixed_size if self.cfg["env"]["fixedSizeKeypointReward"] else self.keypoints_max_dist
        )
        dt = self.control_dt
        tau = self._tau()

        # TIMED: hold goals use the official rule, except that an end stop reached early (after being lost) only
        # starts counting at the scheduled end of the block
        is_move = self.phase == MOVE
        is_hold = ~is_move
        waiting = (self.phase == END) & (tau < self.traj_T)
        near_goal: Tensor = (kp_dist <= keypoint_success_tolerance) & is_hold & ~waiting
        if self.cfg["env"]["forceConsecutiveNearGoalSteps"]:
            self.near_goal_steps = (self.near_goal_steps + near_goal) * near_goal
        else:
            self.near_goal_steps += near_goal
        static_success = (self.near_goal_steps >= self.success_steps) & is_hold & ~waiting

        # TIMED: tracking of the reference while moving (the goal pose is the reference now, so kp_dist is its distance)
        ref = self._ref(tau)
        # the reference passed a waypoint: restarts the official per-goal timer (600 steps), as reaching a goal would;
        # long blocks (up to ~14 s at level 1) would otherwise time out
        wp_tick = (is_move | waiting) & (ref["k"] != self.traj_idx)
        self.traj_idx = torch.where(is_move | waiting, ref["k"], self.traj_idx)
        centre = velocity_window_centre(self._head_hist_n, self.traj_vel_window, self.tm_legacy_centre)
        tau_v = (self.traj_clock.float() - centre).clamp(min=0.0) * dt
        ref_v = self._ref(tau_v)
        v_ref = ref_v["vel"]  # reference velocity at the centre of the head-velocity window
        speed_ref = v_ref.norm(dim=-1).clamp(min=self.traj_v_floor)
        # v4.2: accelerating / decelerating reference and the settle window after it (at the same time as v_ref)
        a_ref_v = self._ref_accel(tau_v, ref_v["tan"])
        transient, settle, self.traj_since_tr, self.traj_last_tr = phase_window(
            a_ref_v, is_move, self.traj_since_tr, self.traj_last_tr, self.tm_phase_acc, self.tm_settle)
        weighted = transient | settle
        w_phase = 1.0 + (self.tm_phase_w - 1.0) * weighted.float()
        dv = (self.head_vel - v_ref).norm(dim=-1)
        # tracking tolerances of each env's own block level (equal to the global level without mixLevels)
        lv = self.traj_block_level
        q_pos, q_pos_n = tracking_kernel(kp_dist, self._range_at("sigma_pos", lv), self.tm_sigma_pos_wide,
                                         self.tm_wide_share)
        q_v, q_v_n = tracking_kernel(dv / speed_ref, self._range_at("sigma_v", lv), self.tm_sigma_v_wide,
                                     self.tm_wide_share)
        r_track = (self.tm_w_pos * q_pos + self.tm_w_vel * q_v) * is_move * w_phase
        rows = torch.arange(self.num_envs, device=self.device)
        domega = (self.object_angvel - self.traj_omega[rows, self.traj_idx]).norm(dim=-1)
        r_omega = -self.tm_omega_pen * (domega * self.traj_omega_lever / speed_ref).clamp(max=self.traj_dense_cap)
        r_omega = r_omega * is_move
        keypoint_rew = keypoint_rew * is_hold  # the progress term is for hold goals only
        lost_now = is_move & (kp_dist > self.traj_abandon)
        end_now = is_move & ((self.traj_clock + 1).float() * dt >= self.traj_T)
        track_succ = (is_move & (kp_dist <= self._range_at("eps_kp", lv))
                      & (dv < self._range_at("eps_v", lv) * speed_ref))
        self.traj_lost |= lost_now

        goal_advance = static_success | lost_now | end_now
        self.successes += static_success
        self.reset_goal_buf[:] = goal_advance

        object_lin_vel_penalty = -torch.sum(torch.square(self.object_linvel), dim=-1)
        object_ang_vel_penalty = -torch.sum(torch.square(self.object_angvel), dim=-1)
        self.rewards_episode["raw_fingertip_delta_rew"] += fingertip_delta_rew
        self.rewards_episode["raw_hand_delta_penalty"] += hand_delta_penalty
        self.rewards_episode["raw_lifting_rew"] += lifting_rew
        self.rewards_episode["raw_keypoint_rew"] += keypoint_rew
        self.rewards_episode["raw_object_lin_vel_penalty"] += object_lin_vel_penalty
        self.rewards_episode["raw_object_ang_vel_penalty"] += object_ang_vel_penalty

        fingertip_delta_rew *= self.distance_delta_rew_scale
        hand_delta_penalty *= self.distance_delta_rew_scale * 0  # currently disabled (as in SimToolReal)
        lifting_rew *= self.lifting_rew_scale
        keypoint_rew *= self.keypoint_rew_scale
        object_lin_vel_penalty *= self.object_lin_vel_penalty_scale
        object_ang_vel_penalty *= self.object_ang_vel_penalty_scale
        kuka_actions_penalty, hand_actions_penalty = self._action_penalties()

        bonus_hold = near_goal * (self.reach_goal_bonus / self.success_steps)
        if self.cfg["env"]["forceConsecutiveNearGoalSteps"]:
            bonus_hold = static_success * self.reach_goal_bonus
        bonus_rew = bonus_hold + r_track + r_omega  # logged together under bonus_rew

        reward = (
            fingertip_delta_rew + hand_delta_penalty + lifting_rew + lift_bonus_rew + keypoint_rew
            + kuka_actions_penalty + hand_actions_penalty + bonus_rew + object_lin_vel_penalty + object_ang_vel_penalty
        )
        self.rew_buf[:] = reward

        resets = self._compute_resets(goal_advance | wp_tick)  # per-goal timer: restarts on goal advance / waypoint
        self.reset_buf[:] = resets
        if self.cfg["env"]["forceNoReset"]:
            self.reset_buf[:] = False

        self.extras["successes"] = self.prev_episode_successes
        self.extras["success_ratio"] = self.prev_episode_successes.mean().item() / self.max_consecutive_successes
        self.extras["closest_keypoint_max_dist"] = self.prev_episode_closest_keypoint_max_dist
        self.true_objective = self._true_objective()
        self.extras["true_objective"] = self.true_objective
        rewards = [
            (fingertip_delta_rew, "fingertip_delta_rew"), (hand_delta_penalty, "hand_delta_penalty"),
            (lifting_rew, "lifting_rew"), (lift_bonus_rew, "lift_bonus_rew"), (keypoint_rew, "keypoint_rew"),
            (kuka_actions_penalty, "kuka_actions_penalty"), (hand_actions_penalty, "hand_actions_penalty"),
            (bonus_rew, "bonus_rew"), (object_lin_vel_penalty, "object_lin_vel_penalty"),
            (object_ang_vel_penalty, "object_ang_vel_penalty"), (reward, "total_reward"),
        ]
        episode_cumulative = dict()
        for rew_value, rew_name in rewards:
            self.rewards_episode[rew_name] += rew_value
            episode_cumulative[rew_name] = rew_value
        self.extras["rewards_episode"] = self.rewards_episode
        self.extras["episode_cumulative"] = episode_cumulative

        self._timed_accumulate(is_move, is_hold, waiting, ref, v_ref, speed_ref, kp_dist, dv, q_pos, q_v, r_track,
                               r_omega, keypoint_rew, bonus_hold, static_success, track_succ, lost_now, domega,
                               weighted=weighted, settle=settle, q_narrow=(q_pos_n, q_v_n))
        self._timed_update_curriculum_and_stats()

        # TIMED: advance the clock; moving envs that go on get the next reference as their goal
        self.traj_clock += ((self.phase == MOVE) | (self.phase == END)).long()
        cont = (is_move & ~goal_advance).unsqueeze(-1)
        nxt = self._ref(self._tau())
        self.goal_states[:, 0:3] = torch.where(cont, nxt["pos"], self.goal_states[:, 0:3])
        self.goal_states[:, 3:7] = torch.where(cont, nxt["quat"], self.goal_states[:, 3:7])
        self.vel_goal[:] = torch.where(cont, nxt["vel"], self.vel_goal)
        return self.rew_buf, static_success

    # ------------------------------------------------------------------------------------------------------------------
    # Diagnostics and curriculum
    # ------------------------------------------------------------------------------------------------------------------
    def _timed_accumulate(self, is_move, is_hold, waiting, ref, v_ref, speed_ref, kp_dist, dv, q_pos, q_v, r_track,
                          r_omega, keypoint_rew, bonus_hold, static_success, track_succ, lost_now, domega,
                          weighted=None, settle=None, q_narrow=None):
        mv = is_move.float()
        tan = ref["tan"]
        rel = self.head_pos - ref["head"]
        lag = (rel * tan).sum(-1)  # > 0: ahead of the reference

        def perp(v):
            return v - (v * tan).sum(-1, keepdim=True) * tan

        lat = perp(rel).norm(dim=-1)
        v_along = (self.head_vel * tan).sum(-1)
        v_rel = v_along / speed_ref
        v_perp = perp(self.head_vel).norm(dim=-1) / speed_ref
        ref_speed = v_ref.norm(dim=-1)
        a_arm = self.actions[:, :7].abs() if hasattr(self, "actions") else torch.zeros(self.num_envs, 7,
                                                                                         device=self.device)
        v_tr = windowed_velocity(self._obj_hist, self._head_hist_n, self.traj_vel_window, self.control_dt,
                                 self.object_linvel)
        v_rot = self.head_vel - v_tr
        cr = mv * (ref_speed >= 0.9 * self.traj_peak).float() * (self.traj_peak > self.traj_v_floor).float()
        c_slow = cr * (ref_speed < 0.22).float()
        c_fast = cr * (ref_speed > 0.28).float()
        end_done = static_success & (self.phase == END)
        tau = self._tau()
        dt = self.control_dt
        a_ref = ((self._ref(tau + dt)["vel"] - self._ref((tau - dt).clamp(min=0.0))["vel"]) * tan).sum(-1) / (2 * dt)
        dv_abs = (self.head_vel - v_ref).norm(dim=-1)
        ph = {"acc": mv * (a_ref > 1.0).float(), "std": mv * (a_ref.abs() <= 1.0).float(),
              "dec": mv * (a_ref < -1.0).float()}
        vals = {
            "steps_move": mv.sum(), "steps_hold": (is_hold & ~waiting).float().sum(), "steps_wait": waiting.float().sum(),
            "track_succ": track_succ.float().sum(), "sum_d": (kp_dist * mv).sum(), "sum_dv": (dv / speed_ref * mv).sum(),
            "sum_vpar": (v_rel * mv).sum(), "sum_vperp": (v_perp * mv).sum(), "sum_lag": (lag * mv).sum(),
            "sum_lat": (lat * mv).sum(), "sum_qpos": (q_pos * mv).sum(), "sum_qv": (q_v * mv).sum(),
            "sum_head_speed": (v_along * mv).sum(), "sum_ref_speed": (ref_speed * mv).sum(),
            "sv_s": (v_rel * mv).sum(), "sv_ss": (v_rel * v_rel * mv).sum(),
            "sat": (mv * (a_arm > 0.95).float().mean(-1)).sum(), "absa": (mv * a_arm.mean(-1)).sum(),
            "sum_omega": (self.object_angvel.norm(dim=-1) * mv).sum(),
            "sum_vperp_tr": (perp(v_tr).norm(dim=-1) / speed_ref * mv).sum(),
            "sum_vperp_rot": (perp(v_rot).norm(dim=-1) / speed_ref * mv).sum(),
            "rew_track": r_track.sum(), "rew_omega": r_omega.sum(), "kp_rew_hold": keypoint_rew.sum(),
            "bonus_hold": bonus_hold.sum(),
            "cr_n": cr.sum(), "cr_x": (cr * ref_speed).sum(), "cr_y": (cr * v_along).sum(),
            "cr_xx": (cr * ref_speed * ref_speed).sum(), "cr_xy": (cr * ref_speed * v_along).sum(),
            "cr_yy": (cr * v_along * v_along).sum(),
            "cs_n": c_slow.sum(), "cs_x": (c_slow * ref_speed).sum(), "cs_y": (c_slow * v_along).sum(),
            "cf_n": c_fast.sum(), "cf_x": (c_fast * ref_speed).sum(), "cf_y": (c_fast * v_along).sum(),
            "blocks_completed": (end_done & ~self.traj_lost).float().sum(), "blocks_lost": lost_now.float().sum(),
            "static_success": static_success.float().sum(),
        }
        hard_m = self.traj_block_level >= self.tm_hard_level - 1e-6
        hard = mv * hard_m.float()
        vals.update({"hard_lost": (lost_now & hard_m).float().sum(), "hard_steps": hard.sum(),
                     "hard_track": (track_succ.float() * hard).sum(), "hard_dec_n": (ph["dec"] * hard).sum(),
                     "hard_dec_dv": (ph["dec"] * hard * dv_abs).sum()})
        if weighted is not None:
            st = settle.float()
            v_hat = v_ref / v_ref.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            err = ((self.head_vel * v_hat).sum(-1) - v_ref.norm(dim=-1)) / speed_ref  # signed, relative
            s_acc, s_dec = st * (self.traj_last_tr > 0).float(), st * (self.traj_last_tr < 0).float()
            vals.update({"w_steps": weighted.float().sum(), "st_n": st.sum(), "st_dv": (st * dv_abs).sum(),
                         "st_acc_n": s_acc.sum(), "st_acc_err": (s_acc * err).sum(), "st_dec_n": s_dec.sum(),
                         "st_dec_err": (s_dec * err).sum()})
        if q_narrow is not None:
            vals.update({"sum_qpos_n": (q_narrow[0] * mv).sum(), "sum_qv_n": (q_narrow[1] * mv).sum()})
        for name, m in ph.items():
            vals[f"ph_n_{name}"] = m.sum()
            vals[f"ph_dv_{name}"] = (m * dv_abs).sum()
            vals[f"ph_lag_{name}"] = (m * lag).sum()
        idx = torch.tensor([TT[k] for k in vals], device=self.device)
        self._tt.index_add_(0, idx, torch.stack(list(vals.values())).float())
        # curriculum: tracking success over all scheduled moving steps (the remaining time of a lost block counts as
        # failed); static guard as before
        self._tt_block += torch.stack([track_succ.float().sum(), mv.sum() + waiting.float().sum(),
                                       static_success.float().sum(), static_success.float().sum()])

    def _timed_update_curriculum_and_stats(self):
        self._vel_step_count += 1
        if self._vel_step_count % self.vel_stats_every != 0:
            self.extras.update(self._vel_stats)
            return
        a = self._tt.cpu().tolist()
        g = {k: a[i] for k, i in TT.items()}
        self._tt.zero_()
        nm = max(g["steps_move"], 1.0)
        c = self.traj_cur
        m1 = g["sv_s"] / nm
        m2 = g["sv_ss"] / nm
        st = {
            "traj/level": self._traj_curriculum.level, "traj/v_max": c["v_max"], "traj/eps_kp": c["eps_kp"],
            "traj/eps_v": c["eps_v"], "traj/sigma_pos": c["sigma_pos"], "traj/sigma_v": c["sigma_v"],
            "traj/arm_speed_mult": self._vel_arm_mult, "traj/n_seg_max": self.traj_params.n_seg_max,
            "traj/track_success": g["track_succ"] / max(g["steps_move"] + g["steps_wait"], 1.0),
            "traj/lost_rate": g["blocks_lost"] / max(g["blocks_started"], 1.0),
            "traj/kp_dist_moving": g["sum_d"] / nm, "traj/dv_rel": g["sum_dv"] / nm,
            "traj/v_par_rel": g["sum_vpar"] / nm, "traj/v_perp_rel": g["sum_vperp"] / nm,
            "traj/lag": g["sum_lag"] / nm, "traj/lateral": g["sum_lat"] / nm,
            "traj/q_pos": g["sum_qpos"] / nm, "traj/q_v": g["sum_qv"] / nm,
            "traj/head_speed_moving": g["sum_head_speed"] / nm, "traj/ref_speed_moving": g["sum_ref_speed"] / nm,
            "traj/speed_rel_cv_moving": math.sqrt(max(m2 - m1 * m1, 0.0)) / max(abs(m1), 1e-6),
            "traj/arm_action_saturation_moving": g["sat"] / nm, "traj/arm_action_abs_moving": g["absa"] / nm,
            "traj/ang_speed_moving": g["sum_omega"] / nm,
            "traj/v_perp_trans_rel": g["sum_vperp_tr"] / nm, "traj/v_perp_rot_rel": g["sum_vperp_rot"] / nm,
            "traj/rew_track_per_moving_step": g["rew_track"] / nm, "traj/rew_omega_per_moving_step": g["rew_omega"] / nm,
            "traj/frac_steps_moving": g["steps_move"] / max(g["steps_move"] + g["steps_hold"] + g["steps_wait"], 1.0),
            "traj/blocks_started": g["blocks_started"], "traj/blocks_completed": g["blocks_completed"],
            "traj/blocks_failed": g["blocks_failed"],
            "traj/chained_frac": g["blocks_chained"] / max(g["blocks_started"], 1.0),
            "traj/infeasible_frac": g["blocks_infeasible"] / max(g["blocks_sampled"], 1.0),
            "static/success_rate": g["static_success"] / max(g["static_success"] + g["static_fail"], 1.0),
            "bonus/hold_per_step": g["bonus_hold"] / max(g["steps_hold"], 1.0),
        }
        for name in ("acc", "std", "dec"):
            n_p = max(g[f"ph_n_{name}"], 1.0)
            st[f"traj/phase_{name}_share"] = g[f"ph_n_{name}"] / nm
            st[f"traj/phase_{name}_dv"] = g[f"ph_dv_{name}"] / n_p
            st[f"traj/phase_{name}_lag"] = g[f"ph_lag_{name}"] / n_p
        st["traj/a_max"] = c["a_max"]
        for k, name in (("cs", "slow"), ("cf", "fast")):
            n_c = max(g[f"{k}_n"], 1.0)
            st[f"traj/cruise_{name}_ref_speed"] = g[f"{k}_x"] / n_c
            st[f"traj/cruise_{name}_head_speed"] = g[f"{k}_y"] / n_c
        # cruise regression: pooled until 3000 cruise steps, never NaN in the logs
        self._tcr_pool = [p + g[k] for p, k in zip(self._tcr_pool, ("cr_n", "cr_x", "cr_y", "cr_xx", "cr_xy", "cr_yy"))]
        if self._tcr_pool[0] >= 3000:
            slope, corr = regression_stats(*self._tcr_pool)
            if math.isfinite(slope) and math.isfinite(corr):
                self._tcr_last = (slope, corr, self._tcr_pool[0])
            self._tcr_pool = [0.0] * 6
        st["traj/cruise_speed_slope"], st["traj/cruise_speed_corr"], st["traj/cruise_steps"] = self._tcr_last
        # per-block difficulty (only for windows that contain such blocks / steps)
        if g["blocks_started"] > 0:
            st["traj/block_level_mean"] = g["blk_lv_sum"] / g["blocks_started"]
            st["traj/hard_block_frac"] = g["blk_hard_started"] / g["blocks_started"]
        if g["blk_hard_started"] > 0:
            st["traj/hard_lost_rate"] = g["hard_lost"] / g["blk_hard_started"]
        if g["hard_steps"] > 0:
            st["traj/hard_track_success"] = g["hard_track"] / g["hard_steps"]
        if g["hard_dec_n"] > 0:
            st["traj/hard_dec_dv"] = g["hard_dec_dv"] / g["hard_dec_n"]
        # v4.2: weighted share, settle window, speed-change events of the blocks sampled in this window
        st["traj/phase_weighted_share"] = g["w_steps"] / nm
        st["traj/settle_share"] = g["st_n"] / nm
        if g["st_n"] > 0:
            st["traj/settle_dv"] = g["st_dv"] / g["st_n"]
        if g["st_acc_n"] > 0:
            st["traj/settle_after_acc_speed_err"] = g["st_acc_err"] / g["st_acc_n"]
        if g["st_dec_n"] > 0:
            st["traj/settle_after_dec_speed_err"] = g["st_dec_err"] / g["st_dec_n"]
        st["traj/q_pos_narrow"] = g["sum_qpos_n"] / nm
        st["traj/q_v_narrow"] = g["sum_qv_n"] / nm
        ch = self._traj_changes.cpu().tolist()
        self._traj_changes.zero_()
        if ch[0] > 0:
            st["traj/speed_change_block_frac"] = ch[1] / ch[0]
            st["traj/speed_change_events_per_block"] = ch[2] / ch[0]

        if self._tm_sched is not None:
            sc = self._tm_sched
            sc.add(g["blocks_lost"], g["blocks_started"], g["static_success"], g["static_success"] + g["static_fail"])
            old = self._traj_curriculum.level
            decision = sc.update(self._vel_step_count)
            if decision == "up":
                self._traj_curriculum.level = sc.level
                self._vel_apply_level()
                if int(sc.level * 20 + 1e-6) != int(old * 20 + 1e-6):  # print every 0.05
                    print(f"[trajectory] schedule: L_max {sc.level:.2f} at step {self._vel_step_count}")
            elif decision == "brake":
                print(f"[trajectory] schedule held at L_max {sc.level:.2f} (step {self._vel_step_count}): lost rate or "
                      f"static success outside the brake limits")
            st["traj/sched_braked"] = sc.braked
        else:
            b = self._tt_block.cpu().tolist()
            decision = self._traj_curriculum.decide(b[0], b[1], b[2], b[3], self._vel_step_count)
            if decision is not None:
                print(f"[trajectory] curriculum block: tracking success {b[0]:.0f}/{b[1]:.0f}, static "
                      f"{b[2]:.0f}/{b[3]:.0f} -> {decision}, level {self._traj_curriculum.level:.2f}")
                self._tt_block.zero_()
                if decision in ("up", "down"):
                    self._vel_apply_level()
        self._vel_stats = {k: v for k, v in st.items() if math.isfinite(v)}

        if self._vel_step_count % self.vel_print_every == 0:
            print(
                f"[trajectory] step {self._vel_step_count} (timed) level {st['traj/level']:.2f} arm "
                f"x{st['traj/arm_speed_mult']:.2f} | track succ {st['traj/track_success']:.2f} lost "
                f"{st['traj/lost_rate']:.2f} | d {st['traj/kp_dist_moving'] * 100:.1f} cm q_pos {st['traj/q_pos']:.2f} "
                f"q_v {st['traj/q_v']:.2f} |dv|/|v_ref| {st['traj/dv_rel']:.2f} v_par {st['traj/v_par_rel']:.2f} v_perp "
                f"{st['traj/v_perp_rel']:.2f} lag {st['traj/lag'] * 100:+.1f} cm lateral {st['traj/lateral'] * 100:.1f} cm"
                f" | speed head/ref {st['traj/head_speed_moving']:.2f}/{st['traj/ref_speed_moving']:.2f} CV "
                f"{st['traj/speed_rel_cv_moving']:.2f} | arm |a| {st['traj/arm_action_abs_moving']:.2f} sat "
                f"{st['traj/arm_action_saturation_moving']:.2f} | omega {st['traj/ang_speed_moving']:.2f} rad/s v_perp "
                f"trans/rot {st['traj/v_perp_trans_rel']:.2f}/{st['traj/v_perp_rot_rel']:.2f} | cruise slope "
                f"{st['traj/cruise_speed_slope']:.2f} corr {st['traj/cruise_speed_corr']:.2f} "
                f"(n {st['traj/cruise_steps']:.0f}) ref->head slow {st['traj/cruise_slow_ref_speed']:.2f}->"
                f"{st['traj/cruise_slow_head_speed']:.2f} fast {st['traj/cruise_fast_ref_speed']:.2f}->"
                f"{st['traj/cruise_fast_head_speed']:.2f} | static succ {st['static/success_rate']:.2f} | blocks "
                f"{st['traj/blocks_started']:.0f} done {st['traj/blocks_completed']:.0f} failed "
                f"{st['traj/blocks_failed']:.0f} chained {st['traj/chained_frac']:.2f} infeasible "
                f"{st['traj/infeasible_frac']:.2f} | moving steps {st['traj/frac_steps_moving']:.2f} | track rew/step "
                f"{st['traj/rew_track_per_moving_step']:.2f} | a_max {st['traj/a_max']:.1f} | accel/steady/decel "
                f"share {st['traj/phase_acc_share']:.2f}/{st['traj/phase_std_share']:.2f}/{st['traj/phase_dec_share']:.2f}"
                f" |dv| {st['traj/phase_acc_dv']:.3f}/{st['traj/phase_std_dv']:.3f}/{st['traj/phase_dec_dv']:.3f} m/s lag "
                f"{st['traj/phase_acc_lag'] * 100:+.1f}/{st['traj/phase_std_lag'] * 100:+.1f}/"
                f"{st['traj/phase_dec_lag'] * 100:+.1f} cm"
                + (f" | mix: block level {st.get('traj/block_level_mean', float('nan')):.2f} hard share "
                   f"{st.get('traj/hard_block_frac', float('nan')):.2f}, hard: track "
                   f"{st.get('traj/hard_track_success', float('nan')):.2f} lost "
                   f"{st.get('traj/hard_lost_rate', float('nan')):.2f} decel |dv| "
                   f"{st.get('traj/hard_dec_dv', float('nan')):.3f} m/s"
                   + (f" braked {self._tm_sched.braked}" if self._tm_sched is not None else "")
                   if (self.tm_mix or self._tm_sched is not None) else "")
                + f" | weighted share {st['traj/phase_weighted_share']:.2f} settle share {st['traj/settle_share']:.2f}"
                f" |dv| {st.get('traj/settle_dv', float('nan')):.3f} m/s, speed err after accel "
                f"{st.get('traj/settle_after_acc_speed_err', float('nan')):+.2f} after decel "
                f"{st.get('traj/settle_after_dec_speed_err', float('nan')):+.2f} | blocks with speed changes "
                f"{st.get('traj/speed_change_block_frac', float('nan')):.2f} "
                f"({st.get('traj/speed_change_events_per_block', float('nan')):.2f} events/block)"
                f" | narrow q_pos {st['traj/q_pos_narrow']:.3f} q_v {st['traj/q_v_narrow']:.3f}"
            )
        self.extras.update(self._vel_stats)
