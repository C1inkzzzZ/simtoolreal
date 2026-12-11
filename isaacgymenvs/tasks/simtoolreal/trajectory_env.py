"""SimToolReal with smooth trajectory goals (pose + head velocity per waypoint), for fine-tuning.

Builds on SimToolRealVelocity (head kinematics, velocity observations, arm-speed multiplier, curriculum class, the
two observation hooks) and replaces its goal logic. Design and rationale: finetune_velocity/docs/devlog.md section 14.

Goal sequence of an episode: the official first goal (pick-up), then blocks:
  static block (prob 1 - motionBlockProb): one official delta goal.
  motion block: SET (the set pose, an official delta goal, possibly turned for a downward start) -> MOVE waypoints
                along a smooth head path, each with a head velocity -> END (the end stop).
SET, END and static blocks are hold goals with the official rule (successTolerance * keypointScale for successSteps
steps, reachGoalBonus / successSteps per near step). A MOVE waypoint is passed when it is reached (keypoint distance
<= eps_kp) or crossed (the head is past its normal plane); passing pays B * q_pos * q_v once, with B = passBudget *
reachGoalBonus / (number of moving waypoints of the block). If the head strays more than abandonDist from the current
waypoint, the rest of the block is abandoned and the goal jumps to its end stop. Only hold goals count as successes
(the official "at most maxConsecutiveSuccesses goals per episode" keeps its meaning).

v3.1 (devlog section 20): the head velocity used for reward, success and observation is the average over the last
velWindow control steps (v3's one-step difference was dominated by millimetre jitter); every moving step pays
-denseVelPenalty * min(|v_head - v_g| / max(|v_g|, vFloor), denseVelCap) (a penalty, so neither rushing nor dawdling
pays); and goal_preview shows the waypoints previewOffsets ahead in addition to goal_lookahead.
"""

import math
from typing import Tuple

# isort: off
from isaacgym import gymapi  # noqa: F401  (must precede torch)
import torch
from torch import Tensor
# isort: on

from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
from isaacgymenvs.tasks.simtoolreal.trajectory_goals import (
    PassParams, TrajParams, preview_indices, push_head_history, quat_slerp_xyzw, regression_stats, sample_motion_chunks,
    sliding_goal_fraction, waypoint_angular_velocity, waypoint_pass, windowed_velocity,
)
from isaacgymenvs.tasks.simtoolreal.velocity_env import STATIC, STRIKE, SimToolRealVelocity
from isaacgymenvs.tasks.simtoolreal.velocity_goals import VelocityCurriculum, lerp, quat_rotate_xyzw

PLAIN, SET, MOVE, END = 0, 1, 2, 3

T_ACC_NAMES = [
    "blocks_sampled", "blocks_infeasible", "blocks_started", "blocks_completed", "blocks_failed", "abandons",
    "passes", "reached", "crossed", "pass_success", "sum_qpos", "sum_qv", "sum_dv_rel", "sum_v_par_rel",
    "sum_v_perp_rel", "sum_lateral", "sum_along", "sum_kp_at_pass", "sum_head_speed_move", "sum_goal_speed_move",
    "static_success", "static_fail", "steps_hold", "steps_move", "kp_rew_hold", "kp_rew_move", "bonus_hold",
    "bonus_move", "sum_fd_vs_analytic", "blocks_chained", "pen_move",
    # cruise-speed check: passes at >= 90% of the block's peak speed; x = commanded speed, y = head speed along the path
    "cr_n", "cr_x", "cr_y", "cr_xx", "cr_xy", "cr_yy",
    # where the sideways head velocity comes from, at passes (same window as the head velocity): the tool origin's
    # translation vs the tool's rotation (omega x r), the tool's angular speed, and whether the sideways velocity
    # points back toward the path (cosine with the direction from the head to the path; lateral offset > 2 mm only)
    "sum_vperp_trans", "sum_vperp_rot", "sum_angspeed", "sum_toward_path", "n_toward_path",
    "pen_omega", "sum_domega",  # angular-velocity penalty (sum over moving steps), |omega - omega_g| at passes
    # stop-and-go check, over moving steps: speed along the path / goal speed, binned by the distance still to go to
    # the current waypoint (far > 2 cm, mid 1-2 cm, near < 1 cm), and its overall mean and mean square (-> CV)
    "sg_n_far", "sg_v_far", "sg_n_mid", "sg_v_mid", "sg_n_near", "sg_v_near", "sv_n", "sv_s", "sv_ss",
    # arm-speed limit check: on moving steps, the share of arm action entries at |a| > 0.95 and the mean |a|
    # (official control: joint targets move by at most armMovingAverage * dofSpeedScale * mult * dt per step); and the
    # head speed along the path on slow (goal < 0.22 m/s) vs fast (goal > 0.28 m/s) cruise passes
    "sat_move", "absa_move", "cs_n", "cs_x", "cs_y", "cf_n", "cf_x", "cf_y",
]
DIAG_WINDOWS = (1, 3, 5)  # head-velocity windows compared at every pass (diagnostics only)
for _w in DIAG_WINDOWS:
    T_ACC_NAMES += [f"sum_dv_w{_w}", f"sum_vperp_w{_w}", f"sum_vpar_w{_w}", f"n_w{_w}"]
T_ACC = {k: i for i, k in enumerate(T_ACC_NAMES)}


class SimToolRealTrajectory(SimToolRealVelocity):
    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        tcfg = dict(cfg["env"].get("trajectory", {}) or {})
        self.tcfg = tcfg
        self.traj_motion_prob = float(tcfg.get("motionBlockProb", 0.6))
        self.traj_pass_budget = float(tcfg.get("passBudget", 1.0))
        # after an end stop, start the next block right there (no new set pose) with this probability
        self.traj_chain_prob = float(tcfg.get("chainProb", 0.5))
        self.traj_reach_dist = float(tcfg.get("reachDist", 0.015))
        # v3.1: velocity window (control steps), per-step velocity penalty on moving waypoints, preview waypoints
        self.traj_vel_window = int(tcfg.get("velWindow", 1))
        self.traj_dense_pen = float(tcfg.get("denseVelPenalty", 0.0))
        self.traj_dense_cap = float(tcfg.get("denseVelCap", 1.5))
        self.traj_preview = [int(o) for o in tcfg.get("previewOffsets", [])]
        # angular velocity: each moving step pays -denseOmegaPenalty * min(|omega - omega_g| * omegaLever / speed_ref,
        # denseVelCap), omega_g from the waypoint orientations (0 on blocks without rotation)
        self.traj_omega_pen = float(tcfg.get("denseOmegaPenalty", 0.0))
        self.traj_omega_lever = float(tcfg.get("omegaLever", 0.1))
        # The pose shown as the goal while moving (the official goal observation and keypoint reward) is this many
        # waypoints ahead of the current one (clamped to the end stop). 0: the current waypoint (v3). Passing, success
        # and the velocity terms always use the current waypoint.
        self.traj_goal_lead = int(tcfg.get("goalLeadWaypoints", 0))
        # Sliding goal: while moving, the shown goal pose slides continuously along the path, about one spacing ahead
        # of the head (sliding_goal_fraction), instead of jumping from waypoint to waypoint. Passing, success and the
        # velocity terms still use the current waypoint. The lead does not depend on the commanded speed.
        self.traj_goal_slide = bool(tcfg.get("goalSlide", False))
        self.traj_ranges = {
            "v_max": tcfg.get("vMax", [0.35, 0.6]),
            "bend_deg": tcfg.get("bendDeg", [0.0, 90.0]),
            "rot_max_deg": tcfg.get("rotMaxDeg", [0.0, 150.0]),
            "n_seg_max": tcfg.get("nSegMax", [1, 6]),
            "cone_deg": tcfg.get("coneDeg", [30.0, 180.0]),
            "p_arc": tcfg.get("pArc", [0.0, 0.4]),
            "arc_max_deg": tcfg.get("arcMaxDeg", [0.0, 180.0]),
            "eps_kp": tcfg.get("epsKp", [0.06, 0.01]),
            "sigma_pos": tcfg.get("sigmaPos", [0.05, 0.01]),
            "sigma_v": tcfg.get("sigmaV", [1.0, 0.15]),
            "eps_v": tcfg.get("epsV", [0.6, 0.15]),
            "arm_speed_mult": tcfg.get("armSpeedMult", [1.5, 6.0]),
            # speed-profile abruptness (devlog section 24): acceleration limit along the path, and the shortest
            # speed-up / slow-down ramps as fractions of the block's path (short ramps = abrupt starts and stops)
            "a_max": self._as_range(tcfg.get("aMax", 3.0)),
            "ramp_up_min": self._as_range(tcfg.get("rampUpMin", 0.15)),
            "ramp_down_min": self._as_range(tcfg.get("rampDownMin", 0.15)),
            "abrupt_frac": self._as_range(tcfg.get("abruptFrac", 0.0)),
            # speed changes inside the motion (v4.2, devlog section 31; trajectory_goals.speed_change_profile): share
            # of blocks with events, events per block at most (rounded), share of events that are near-stop dips.
            # Off by default (v4.1 and earlier)
            "change_prob": self._as_range(tcfg.get("speedChangeProb", 0.0)),
            "change_max": self._as_range(tcfg.get("speedChangeMax", 0)),
            "near_stop_frac": self._as_range(tcfg.get("nearStopFrac", 0.0)),
        }
        self.traj_fixed = dict(
            spacing=float(tcfg.get("spacing", 0.03)),
            k_max=int(tcfg.get("kMax", 48)),
            down_frac=float(tcfg.get("downFrac", 0.25)),
            volume_margin=float(tcfg.get("volumeMargin", 0.10)),
            min_head_z=float(tcfg.get("minHeadZ", 0.58)),
            tries=int(tcfg.get("tries", 8)),
            change_low=float(tcfg.get("speedChangeLow", 0.3)),
            near_stop_speed=tuple(float(x) for x in tcfg.get("nearStopSpeed", [0.03, 0.08])),
            near_stop_dwell=tuple(float(x) for x in tcfg.get("nearStopDwell", [0.0, 0.02])),
        )
        self.traj_v_floor = float(tcfg.get("vFloor", 0.1))
        self.traj_abandon = float(tcfg.get("abandonDist", 0.15))
        cur = dict(tcfg.get("curriculum", {}) or {})
        fixed_level = cur.get("fixedLevel", None)
        self._traj_curriculum = VelocityCurriculum(
            level=float(fixed_level if fixed_level is not None else cur.get("initLevel", 0.0)),
            step=float(cur.get("step", 0.05)),
            up_threshold=float(cur.get("upThreshold", 0.5)),
            down_threshold=float(cur.get("downThreshold", 0.2)),
            min_samples=int(cur.get("minSamples", 4096)),
            static_guard=float(cur.get("staticGuard", 0.5)),
            min_steps_between=int(cur.get("minStepsBetween", 160)),
            fixed=fixed_level is not None,
        )
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)
        # One curriculum for everything (the velocity env's own block/curriculum is not used here).
        self.vel_curriculum = self._traj_curriculum
        self._vel_apply_level()

    # ------------------------------------------------------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _as_range(v):
        """A scalar setting is constant over the curriculum; a pair is (level 0, level 1)."""
        return [float(v), float(v)] if isinstance(v, (int, float)) else [float(v[0]), float(v[1])]

    def _vel_apply_level(self):
        if not hasattr(self, "traj_ranges"):  # called by SimToolRealVelocity.__init__ before our attributes exist
            return super()._vel_apply_level()
        lv = self._traj_curriculum.level
        c = {k: lerp(v, lv) for k, v in self.traj_ranges.items()}
        self.traj_cur = c
        self.traj_params = self._traj_params_at(lv)
        self.pass_params = PassParams(eps_kp=c["eps_kp"], sigma_pos=c["sigma_pos"], sigma_v=c["sigma_v"],
                                      eps_v=c["eps_v"], v_floor=self.traj_v_floor, abandon_dist=self.traj_abandon,
                                      reach_dist=self.traj_reach_dist)
        self._vel_arm_mult = c["arm_speed_mult"]
        # the velocity env's own dict (used in its print / stats code paths) stays defined
        self.vel_cur = {k: lerp(v, lv) for k, v in self.vel_ranges.items()}

    def _traj_params_at(self, lv: float) -> TrajParams:
        """Sampler parameters of a block at difficulty level lv in [0, 1]."""
        c = {k: lerp(v, lv) for k, v in self.traj_ranges.items()}
        return TrajParams(
            v_max=c["v_max"], bend_deg=c["bend_deg"], rot_max_deg=c["rot_max_deg"],
            n_seg_max=max(1, int(round(c["n_seg_max"]))), cone_deg=c["cone_deg"], p_arc=c["p_arc"],
            arc_max_deg=c["arc_max_deg"], a_max=c["a_max"], ramp_up=(c["ramp_up_min"], 0.6),
            ramp_down=(c["ramp_down_min"], 0.4), abrupt_frac=c["abrupt_frac"], change_prob=c["change_prob"],
            change_max=max(0, int(round(c["change_max"]))), near_stop_frac=c["near_stop_frac"], **self.traj_fixed,
        )

    def _vel_alloc(self):
        super()._vel_alloc()
        n, dev, K = self.num_envs, self.device, self.traj_fixed["k_max"]
        self._traj_changes = torch.zeros(3, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.traj_pos = torch.zeros(n, K, 3, device=dev)
        self.traj_quat = torch.zeros(n, K, 4, device=dev)
        self.traj_quat[..., 3] = 1.0
        self.traj_vel = torch.zeros(n, K, 3, device=dev)
        self.traj_tan = torch.zeros(n, K, 3, device=dev)
        self.traj_tan[..., 0] = 1.0
        self.traj_head = torch.zeros(n, K, 3, device=dev)
        self.traj_s = torch.zeros(n, K, device=dev)  # arc length of each waypoint from the block start
        self.traj_n = torch.ones(n, dtype=torch.long, device=dev)
        self.traj_idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.traj_peak = torch.zeros(n, device=dev)  # commanded peak speed of the current block
        self.traj_omega = torch.zeros(n, K, 3, device=dev)  # goal angular velocity while approaching each waypoint
        self.abandon_flag = torch.zeros(n, dtype=torch.bool, device=dev)
        self._tacc = torch.zeros(len(T_ACC_NAMES), device=dev)
        self._tblock = torch.zeros(4, device=dev)  # pass_success, pass_total (+abandons), static_success, static_total
        H = max(self.traj_vel_window, max(DIAG_WINDOWS)) + 1
        self._head_hist = torch.zeros(n, H, 3, device=dev)
        self._head_hist_n = torch.zeros(n, dtype=torch.long, device=dev)
        self._obj_hist = torch.zeros(n, H, 3, device=dev)  # tool origin positions, same steps as _head_hist
        self.head_vel_1step = torch.zeros(n, 3, device=dev)
        # cruise-speed sums, pooled over stats windows until there are enough passes for a regression
        self._cr_pool = [0.0] * 6
        self._cr_last = (0.0, 0.0, 0.0)  # slope, corr, passes (0 passes: not measured yet)
        print(f"[trajectory] motion block prob {self.traj_motion_prob}, level {self._traj_curriculum.level:.2f}, "
              f"k_max {K}, enabled {self.vel_enabled}, velocity window {self.traj_vel_window} steps, dense velocity "
              f"penalty {self.traj_dense_pen} (cap {self.traj_dense_cap}), preview offsets {self.traj_preview}")

    def _traj_ready(self) -> bool:
        return hasattr(self, "phase")

    def populate_sim_buffers(self):
        """v3.1: replace the one-step head velocity by the average over the last velWindow control steps."""
        out = super().populate_sim_buffers()
        if not self._traj_ready():
            return out
        self.head_vel_1step = self.head_vel
        self._obj_hist, _ = push_head_history(self._obj_hist, self._head_hist_n, self.object_pos)
        self._head_hist, self._head_hist_n = push_head_history(self._head_hist, self._head_hist_n, self.head_pos)
        self.head_vel = windowed_velocity(self._head_hist, self._head_hist_n, self.traj_vel_window, self.control_dt,
                                          self.head_vel_analytic)
        return out

    # ------------------------------------------------------------------------------------------------------------------
    # Observations: + goal_lookahead (next waypoint: keypoints rel. to the object's, and its velocity), traj_progress
    # ------------------------------------------------------------------------------------------------------------------
    def _extra_obs_type_sizes(self) -> dict:
        sizes = super()._extra_obs_type_sizes()
        sizes.update({"goal_lookahead": 3 * self.num_keypoints + 3, "traj_progress": 1,
                      "goal_preview": (3 * self.num_keypoints + 3) * len(self.traj_preview)})
        return sizes

    def _next_waypoint_index(self) -> Tensor:
        nxt = torch.where(self.phase == SET, torch.zeros_like(self.traj_idx), self.traj_idx + 1)
        return torch.minimum(nxt, self.traj_n - 1)

    def _add_extra_obs(self, obs_dict: dict) -> None:
        super()._add_extra_obs(obs_dict)
        n = self.num_envs
        per_wp = 3 * self.num_keypoints + 3
        if not self._traj_ready():
            obs_dict["goal_lookahead"] = torch.zeros(n, per_wp, device=self.device)
            obs_dict["traj_progress"] = torch.zeros(n, 1, device=self.device)
            obs_dict["goal_preview"] = torch.zeros(n, per_wp * len(self.traj_preview), device=self.device)
            return
        nidx = self._next_waypoint_index()
        obs_dict["goal_lookahead"] = self._waypoint_obs(nidx)
        if self.traj_preview:
            pidx = preview_indices(nidx, self.traj_n, self.traj_preview)
            obs_dict["goal_preview"] = torch.cat([self._waypoint_obs(pidx[:, j]) for j in range(pidx.shape[1])],
                                                 dim=-1)
        else:
            obs_dict["goal_preview"] = torch.zeros(n, 0, device=self.device)
        n_moving = (self.traj_n - 1).clamp(min=1).float()
        remaining = torch.where(
            self.phase == SET, torch.ones(n, device=self.device),
            torch.where(self.phase == MOVE, (self.traj_n - 1 - self.traj_idx).float() / n_moving,
                        torch.zeros(n, device=self.device)),
        )
        obs_dict["traj_progress"] = remaining.unsqueeze(-1)

    def _waypoint_obs(self, idx: Tensor) -> Tensor:
        """Waypoint idx of the block: its keypoints relative to the object's (12) and its velocity / obsVelScale (3).
        Outside a block (static goals, end stops): the current goal with zero velocity."""
        rows = torch.arange(self.num_envs, device=self.device)
        in_block = ((self.phase == SET) | (self.phase == MOVE)).unsqueeze(-1)
        pos = torch.where(in_block, self.traj_pos[rows, idx], self.goal_states[:, 0:3])
        quat = torch.where(in_block, self.traj_quat[rows, idx], self.goal_states[:, 3:7])
        vel = torch.where(in_block, self.traj_vel[rows, idx], torch.zeros_like(self.vel_goal))
        rel = []
        for i in range(self.num_keypoints):
            kp = pos + quat_rotate_xyzw(quat, self.object_keypoint_offsets[:, i] * self.object_scale_noise_multiplier)
            rel.append(self.obj_keypoint_pos[:, i] - kp)
        return torch.cat(rel + [vel / self.vel_obs_scale], dim=-1)

    def _slide_goal(self, mask: Tensor) -> None:
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        idx = self.traj_idx[ids]
        nxt = torch.minimum(idx + 1, self.traj_n[ids] - 1)
        prev_head = torch.where((idx > 0).unsqueeze(-1), self.traj_head[ids, (idx - 1).clamp(min=0)],
                                self.traj_head[ids, idx] - self.traj_fixed["spacing"] * self.traj_tan[ids, idx])
        f = sliding_goal_fraction(self.head_pos[ids], self.traj_head[ids, idx], prev_head, self.traj_tan[ids, idx])
        self.goal_states[ids, 0:3] = torch.lerp(self.traj_pos[ids, idx], self.traj_pos[ids, nxt], f.unsqueeze(-1))
        self.goal_states[ids, 3:7] = quat_slerp_xyzw(self.traj_quat[ids, idx], self.traj_quat[ids, nxt], f)

    def _kp_dist_to(self, pos: Tensor, quat: Tensor) -> Tensor:
        """Keypoint distance of the object to the pose (pos, quat), computed like the official reward's distance."""
        fixed = self.cfg["env"]["fixedSizeKeypointReward"]
        offs = self.object_keypoint_offsets_fixed_size if fixed else (
            self.object_keypoint_offsets * self.object_scale_noise_multiplier)
        obj = self.obj_keypoint_pos_fixed_size if fixed else self.obj_keypoint_pos
        d = [(obj[:, i] - (pos + quat_rotate_xyzw(quat, offs[:, i]))).norm(dim=-1) for i in range(self.num_keypoints)]
        return torch.stack(d, dim=-1).max(dim=-1).values

    # ------------------------------------------------------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------------------------------------------------------
    def _set_goal(self, ids: Tensor, pos: Tensor, quat: Tensor, vel: Tensor, phase: int):
        self.goal_states[ids, 0:3] = pos
        self.goal_states[ids, 3:7] = quat
        self.vel_goal[ids] = vel
        self.phase[ids] = phase
        self.goal_kind[ids] = STRIKE if phase == MOVE else STATIC  # velocity_phase obs: (0, moving)
        self._write_goal_actor(ids)
        # same per-goal bookkeeping as SimToolReal.reset_target_pose (the keypoint reward restarts from here)
        self.reset_goal_buf[ids] = 0
        self.near_goal_steps[ids] = 0
        self.closest_keypoint_max_dist[ids] = -1
        self.closest_keypoint_max_dist_fixed_size[ids] = -1

    def _go_to_waypoint(self, ids: Tensor, idx: Tensor):
        """Current goal = waypoint idx of the block (the end stop is a hold goal)."""
        self.traj_idx[ids] = idx
        is_end = idx >= self.traj_n[ids] - 1
        for mask, phase in ((~is_end, MOVE), (is_end, END)):
            sel = ids[mask]
            if len(sel) == 0:
                continue
            i = idx[mask]
            vel = self.traj_vel[sel, i] if phase == MOVE else torch.zeros(len(sel), 3, device=self.device)
            shown = torch.minimum(i + self.traj_goal_lead, self.traj_n[sel] - 1) if phase == MOVE else i
            self._set_goal(sel, self.traj_pos[sel, shown], self.traj_quat[sel, shown], vel, phase)

    def _sample_blocks(self, sel: Tensor, chained: bool) -> Tensor:
        """Sample motion blocks starting at the current goal pose of `sel`; store them; return the feasible ids."""
        params = self.traj_params
        if chained:  # the tool is already at rest at the end stop: no turn for a downward start (it would need a hold)
            params = TrajParams(**{**params.__dict__, "down_frac": 0.0})
        out = sample_motion_chunks(
            self.goal_states[sel, 0:3], self.goal_states[sel, 3:7], self.head_offset[sel], self.head_axis[sel],
            self.head_axis_symmetric[sel], self._vel_volume[0], self._vel_volume[1], params,
        )
        feas = out["feasible"]
        self._tacc[T_ACC["blocks_sampled"]] += len(sel)
        self._tacc[T_ACC["blocks_infeasible"]] += (~feas).sum()
        ok = sel[feas]
        if len(ok) == 0:
            return ok
        for name, buf in (("wp_pos", self.traj_pos), ("wp_quat", self.traj_quat), ("wp_vel", self.traj_vel),
                          ("wp_tan", self.traj_tan), ("wp_head", self.traj_head), ("wp_s", self.traj_s)):
            buf[ok] = out[name][feas]
        self.traj_n[ok] = out["n_wp"][feas]
        # speed-change events of the stored blocks: (blocks, blocks with events, events), read by the timed stats
        nc = out["n_changes"][feas]
        self._traj_changes += torch.stack([torch.tensor(float(len(ok)), device=nc.device), (nc > 0).float().sum(),
                                           nc.float().sum()])
        self.traj_idx[ok] = 0
        self.traj_peak[ok] = out["wp_vel"][feas].norm(dim=-1).max(dim=1).values
        self.traj_omega[ok] = waypoint_angular_velocity(out["wp_quat"][feas], out["wp_vel"][feas], out["wp_s"][feas],
                                                        out["n_wp"][feas])
        if not chained:
            # the set pose may have been turned so that the head faces a downward start direction
            self.goal_states[ok, 3:7] = out["set_quat"][feas]
        return ok

    def _maybe_start_blocks(self, ids: Tensor):
        """ids just got an official delta goal: turn some into motion blocks (that goal becomes the set pose)."""
        sel = ids[torch.rand(len(ids), device=self.device) < self.traj_motion_prob]
        if len(sel) == 0:
            return
        ok = self._sample_blocks(sel, chained=False)
        if len(ok) == 0:
            return
        self.phase[ok] = SET
        self._write_goal_actor(ok)

    def reset_target_pose(self, env_ids: Tensor, reset_buf_idxs=None, tensor_reset=True, is_first_goal=True) -> None:
        plain = (
            not self._traj_ready() or not self.vel_enabled or not tensor_reset or reset_buf_idxs is not None
            or len(env_ids) == 0
        )
        if plain:
            SimToolReal.reset_target_pose(self, env_ids, reset_buf_idxs, tensor_reset=tensor_reset,
                                          is_first_goal=is_first_goal)
            if self._traj_ready() and tensor_reset and len(env_ids) > 0:
                ids = env_ids.long()
                self._set_static(ids)
                self.phase[ids] = PLAIN
            return

        ids = env_ids.long()
        chained = ids[:0]
        if is_first_goal:
            fresh, move, set_done = ids, ids[:0], ids[:0]
        else:
            ph = self.phase[ids]
            move, set_done = ids[ph == MOVE], ids[ph == SET]
            end_done = ids[ph == END]
            # after an end stop, the next block can start right there (the tool is at rest): chained blocks
            chain_try = end_done[torch.rand(len(end_done), device=self.device) < self.traj_chain_prob]
            if len(chain_try) > 0:
                chained = self._sample_blocks(chain_try, chained=True)
            keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            keep[chained] = False
            fresh = ids[((ph == PLAIN) | (ph == END)) & keep[ids]]
        if len(move) > 0:
            nxt = torch.where(self.abandon_flag[move], self.traj_n[move] - 1, self.traj_idx[move] + 1)
            self.abandon_flag[move] = False
            self._go_to_waypoint(move, nxt)
        if len(set_done) > 0:
            self._tacc[T_ACC["blocks_started"]] += len(set_done)
            self._go_to_waypoint(set_done, torch.zeros_like(set_done))
        if len(chained) > 0:
            self._tacc[T_ACC["blocks_started"]] += len(chained)
            self._tacc[T_ACC["blocks_chained"]] += len(chained)
            self._go_to_waypoint(chained, torch.zeros_like(chained))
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
            hold = ph != MOVE
            static_fail = alive & hold & ~done & (self.successes[ids] < self.max_consecutive_successes)
            block_fail = alive & ((ph == SET) | (ph == MOVE) | ((ph == END) & ~done))
            move_fail = alive & (ph == MOVE) & ~done  # the waypoint in progress counts as missed
            self._tacc[T_ACC["static_fail"]] += static_fail.sum()
            self._tacc[T_ACC["blocks_failed"]] += block_fail.sum()
            self._tblock[1] += move_fail.sum()
            self._tblock[3] += static_fail.sum()
            self._head_prev_valid[ids] = False
            self._head_hist_n[ids] = 0
            self.abandon_flag[ids] = False
        # bypass SimToolRealVelocity.reset_idx (its statistics are for v1/v2 goals)
        SimToolReal.reset_idx(self, env_ids, reset_buf_idxs, episode_reset=episode_reset, tensor_reset=tensor_reset)

    # ------------------------------------------------------------------------------------------------------------------
    # Reward (SimToolReal.compute_kuka_reward with the trajectory changes marked TRAJ)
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

        # TRAJ: hold goals (static blocks, set poses, end stops) use the official rule, unchanged
        is_move = self.phase == MOVE
        is_hold = ~is_move
        near_goal: Tensor = (kp_dist <= keypoint_success_tolerance) & is_hold
        if self.cfg["env"]["forceConsecutiveNearGoalSteps"]:
            self.near_goal_steps = (self.near_goal_steps + near_goal) * near_goal
        else:
            self.near_goal_steps += near_goal
        static_success = (self.near_goal_steps >= self.success_steps) & is_hold

        # TRAJ: moving waypoints are passed (reached or crossed) or abandoned
        rows = torch.arange(self.num_envs, device=self.device)
        if self.traj_goal_lead > 0 or self.traj_goal_slide:  # shown goal ahead: judge by the distance to the waypoint
            kp_dist = torch.where(is_move, self._kp_dist_to(self.traj_pos[rows, self.traj_idx],
                                                            self.traj_quat[rows, self.traj_idx]), kp_dist)
        pp = waypoint_pass(kp_dist, self.head_pos, self.head_vel, self.traj_head[rows, self.traj_idx],
                           self.traj_tan[rows, self.traj_idx], self.vel_goal, self.pass_params)
        passed = pp["passed"] & is_move
        abandon = pp["abandon"] & is_move
        self.abandon_flag |= abandon
        n_moving = (self.traj_n - 1).clamp(min=1).float()
        bonus_move = passed * (self.traj_pass_budget * self.reach_goal_bonus / n_moving) * pp["q_pos"] * pp["q_v"]
        # v3.1: every moving step pays for its velocity error (a penalty: neither rushing nor dawdling pays)
        vel_pen = -self.traj_dense_pen * pp["dv_rel"].clamp(max=self.traj_dense_cap) * is_move
        # ... and for its angular velocity error, as a speed at omegaLever from the axis, relative to the goal speed
        domega = (self.object_angvel - self.traj_omega[rows, self.traj_idx]).norm(dim=-1)
        dw_rel = domega * self.traj_omega_lever / self.vel_goal.norm(dim=-1).clamp(min=self.traj_v_floor)
        omega_pen = -self.traj_omega_pen * dw_rel.clamp(max=self.traj_dense_cap) * is_move

        goal_advance = static_success | passed | abandon
        if self.traj_goal_slide:  # next step's shown goal (envs whose goal advances are set by reset_target_pose)
            self._slide_goal(is_move & ~goal_advance)
        self.successes += static_success  # only hold goals count toward maxConsecutiveSuccesses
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
        bonus_rew = bonus_hold + bonus_move

        reward = (
            fingertip_delta_rew + hand_delta_penalty + lifting_rew + lift_bonus_rew + keypoint_rew
            + kuka_actions_penalty + hand_actions_penalty + bonus_rew + object_lin_vel_penalty + object_ang_vel_penalty
            + vel_pen + omega_pen
        )
        self.rew_buf[:] = reward

        # TRAJ: the per-goal clock restarts whenever the goal moves on
        resets = self._compute_resets(goal_advance)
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

        self._traj_accumulate(is_hold, is_move, keypoint_rew, bonus_hold, bonus_move, static_success, passed, abandon,
                              pp, kp_dist, vel_pen, omega_pen, domega)
        self._traj_update_curriculum_and_stats()
        return self.rew_buf, static_success

    # ------------------------------------------------------------------------------------------------------------------
    # Diagnostics and curriculum
    # ------------------------------------------------------------------------------------------------------------------
    def _traj_accumulate(self, is_hold, is_move, keypoint_rew, bonus_hold, bonus_move, static_success, passed,
                         abandon, pp, kp_dist, vel_pen, omega_pen, domega):
        pf = passed.float()
        zero = torch.zeros((), device=self.device)
        succ = passed & pp["success"]
        end_done = static_success & (self.phase == END)
        head_speed = self.head_vel.norm(dim=-1)
        goal_speed = self.vel_goal.norm(dim=-1)
        # one-step difference vs the analytic estimate (as logged in v3)
        fd_rel = (self.head_vel_1step - self.head_vel_analytic).norm(dim=-1) / goal_speed.clamp(min=self.traj_v_floor)
        vals = torch.stack([
            zero, zero, zero, end_done.float().sum(), zero, abandon.float().sum(),
            pf.sum(), (passed & pp["reached"]).float().sum(), (passed & pp["crossed"] & ~pp["reached"]).float().sum(),
            succ.float().sum(), (pp["q_pos"] * pf).sum(), (pp["q_v"] * pf).sum(), (pp["dv_rel"] * pf).sum(),
            (pp["v_par_rel"] * pf).sum(), (pp["v_perp_rel"] * pf).sum(), (pp["lateral"] * pf).sum(),
            (pp["along"] * pf).sum(), (kp_dist * pf).sum(), (head_speed * is_move).sum(), (goal_speed * is_move).sum(),
            static_success.float().sum(), zero, is_hold.float().sum(), is_move.float().sum(),
            (keypoint_rew * is_hold).sum(), (keypoint_rew * is_move).sum(), bonus_hold.sum(), bonus_move.sum(),
            (fd_rel * pf).sum(), zero, vel_pen.sum(),
        ])
        rows = torch.arange(self.num_envs, device=self.device)
        x = goal_speed
        y = (self.head_vel * self.traj_tan[rows, self.traj_idx]).sum(-1)
        cr = (pf * (x >= 0.9 * self.traj_peak).float() * (self.traj_peak > self.traj_v_floor).float())
        vals = torch.cat([vals, torch.stack([cr.sum(), (cr * x).sum(), (cr * y).sum(), (cr * x * x).sum(),
                                             (cr * x * y).sum(), (cr * y * y).sum()])])
        # sideways head velocity: translation of the tool origin vs rotation of the tool (they add up exactly)
        tan = self.traj_tan[rows, self.traj_idx]
        ref = goal_speed.clamp(min=self.traj_v_floor)
        v_tr = windowed_velocity(self._obj_hist, self._head_hist_n, self.traj_vel_window, self.control_dt,
                                 self.object_linvel)
        v_rot = self.head_vel - v_tr

        def perp(v):
            return v - (v * tan).sum(-1, keepdim=True) * tan

        rel = self.head_pos - self.traj_head[rows, self.traj_idx]
        lat = perp(rel)
        vp = perp(self.head_vel)
        lat_n = lat.norm(dim=-1)
        toward = -(vp * lat).sum(-1) / (vp.norm(dim=-1) * lat_n).clamp(min=1e-9)
        mt = pf * (lat_n > 0.002).float()
        vals = torch.cat([vals, torch.stack([
            (perp(v_tr).norm(dim=-1) / ref * pf).sum(), (perp(v_rot).norm(dim=-1) / ref * pf).sum(),
            (self.object_angvel.norm(dim=-1) * pf).sum(), (toward * mt).sum(), mt.sum(),
            omega_pen.sum(), (domega * pf).sum(),
        ])])
        # stop-and-go check
        mv = is_move.float()
        along = (rel * tan).sum(-1)
        v_rel = (self.head_vel * tan).sum(-1) / ref
        bins = [mv * (along < -0.02).float(), mv * ((along >= -0.02) & (along < -0.01)).float(),
                mv * (along >= -0.01).float()]
        sg = []
        for b in bins:
            sg += [b.sum(), (b * v_rel).sum()]
        vals = torch.cat([vals, torch.stack(sg + [mv.sum(), (mv * v_rel).sum(), (mv * v_rel * v_rel).sum()])])
        a_arm = self.actions[:, :7].abs() if hasattr(self, "actions") else torch.zeros(self.num_envs, 7, device=self.device)
        c_slow = cr * (x < 0.22).float()
        c_fast = cr * (x > 0.28).float()
        vals = torch.cat([vals, torch.stack([
            (mv * (a_arm > 0.95).float().mean(-1)).sum(), (mv * a_arm.mean(-1)).sum(),
            c_slow.sum(), (c_slow * x).sum(), (c_slow * y).sum(), c_fast.sum(), (c_fast * x).sum(), (c_fast * y).sum(),
        ])])
        # the same passes judged with other velocity windows (diagnostics: how much of the error is jitter)
        diag = []
        for w in DIAG_WINDOWS:
            vw = windowed_velocity(self._head_hist, self._head_hist_n, w, self.control_dt, self.head_vel_analytic)
            pw = waypoint_pass(kp_dist, self.head_pos, vw, self.traj_head[rows, self.traj_idx],
                               self.traj_tan[rows, self.traj_idx], self.vel_goal, self.pass_params)
            mw = pf * (self._head_hist_n > w).float()
            diag += [(pw["dv_rel"] * mw).sum(), (pw["v_perp_rel"] * mw).sum(), (pw["v_par_rel"] * mw).sum(), mw.sum()]
        vals = torch.cat([vals, torch.stack(diag)])
        self._tacc += vals
        # curriculum blocks: moving-waypoint success over passed + abandoned (+ missed at reset), static guard
        self._tblock += torch.stack([succ.float().sum(), pf.sum() + abandon.float().sum(),
                                     static_success.float().sum(), static_success.float().sum()])

    def _traj_update_curriculum_and_stats(self):
        self._vel_step_count += 1
        if self._vel_step_count % self.vel_stats_every == 0:
            a = self._tacc.cpu().tolist()
            g = {k: a[i] for k, i in T_ACC.items()}
            n_pass = max(g["passes"], 1.0)
            n_static_end = g["static_success"] + g["static_fail"]
            c = self.traj_cur
            st = {
                "traj/level": self._traj_curriculum.level,
                "traj/v_max": c["v_max"], "traj/eps_kp": c["eps_kp"], "traj/sigma_v": c["sigma_v"],
                "traj/eps_v": c["eps_v"], "traj/arm_speed_mult": self._vel_arm_mult,
                "traj/n_seg_max": self.traj_params.n_seg_max, "traj/p_arc": c["p_arc"],
                "traj/infeasible_frac": g["blocks_infeasible"] / max(g["blocks_sampled"], 1.0),
                "traj/blocks_started": g["blocks_started"], "traj/blocks_completed": g["blocks_completed"],
                "traj/blocks_failed": g["blocks_failed"],
                "traj/chained_frac": g["blocks_chained"] / max(g["blocks_started"], 1.0),
                "traj/abandon_rate": g["abandons"] / max(g["passes"] + g["abandons"], 1.0),
                "traj/pass_success_rate": g["pass_success"] / max(g["passes"] + g["abandons"], 1.0),
                "traj/reached_frac_of_passes": g["reached"] / n_pass,
                "traj/q_pos": g["sum_qpos"] / n_pass, "traj/q_v": g["sum_qv"] / n_pass,
                "traj/dv_rel": g["sum_dv_rel"] / n_pass, "traj/v_par_rel": g["sum_v_par_rel"] / n_pass,
                "traj/v_perp_rel": g["sum_v_perp_rel"] / n_pass, "traj/lateral_at_pass": g["sum_lateral"] / n_pass,
                "traj/along_at_pass": g["sum_along"] / n_pass, "traj/kp_dist_at_pass": g["sum_kp_at_pass"] / n_pass,
                "traj/head_speed_moving": g["sum_head_speed_move"] / max(g["steps_move"], 1.0),
                "traj/goal_speed_moving": g["sum_goal_speed_move"] / max(g["steps_move"], 1.0),
                "traj/frac_steps_moving": g["steps_move"] / max(g["steps_move"] + g["steps_hold"], 1.0),
                "traj/fd_vs_analytic_rel": g["sum_fd_vs_analytic"] / n_pass,
                "traj/vel_penalty_per_moving_step": g["pen_move"] / max(g["steps_move"], 1.0),
                "static/success_rate": g["static_success"] / max(n_static_end, 1.0),
                "kp_rew/hold_per_step": g["kp_rew_hold"] / max(g["steps_hold"], 1.0),
                "kp_rew/move_per_step": g["kp_rew_move"] / max(g["steps_move"], 1.0),
                "bonus/hold_per_step": g["bonus_hold"] / max(g["steps_hold"], 1.0),
                "bonus/move_per_pass": g["bonus_move"] / n_pass,
            }
            # A 16-step window has too few cruise passes for a regression: pool them, and publish once there are
            # at least 300 (the logged value is the latest such estimate; NaN is never logged)
            self._cr_pool = [a + g[k] for a, k in zip(self._cr_pool, ("cr_n", "cr_x", "cr_y", "cr_xx", "cr_xy", "cr_yy"))]
            if self._cr_pool[0] >= 300:
                slope, corr = regression_stats(*self._cr_pool)
                if math.isfinite(slope) and math.isfinite(corr):
                    self._cr_last = (slope, corr, self._cr_pool[0])
                self._cr_pool = [0.0] * 6
            st["traj/cruise_speed_slope"], st["traj/cruise_speed_corr"], st["traj/cruise_passes"] = self._cr_last
            st["traj/v_perp_trans_rel"] = g["sum_vperp_trans"] / n_pass
            st["traj/v_perp_rot_rel"] = g["sum_vperp_rot"] / n_pass
            st["traj/ang_speed_at_pass"] = g["sum_angspeed"] / n_pass
            st["traj/v_perp_toward_path_cos"] = g["sum_toward_path"] / max(g["n_toward_path"], 1.0)
            st["traj/omega_penalty_per_moving_step"] = g["pen_omega"] / max(g["steps_move"], 1.0)
            st["traj/omega_error_at_pass"] = g["sum_domega"] / n_pass
            for b in ("far", "mid", "near"):
                st[f"traj/speed_rel_{b}"] = g[f"sg_v_{b}"] / max(g[f"sg_n_{b}"], 1.0)
            m1 = g["sv_s"] / max(g["sv_n"], 1.0)
            m2 = g["sv_ss"] / max(g["sv_n"], 1.0)
            st["traj/speed_rel_mean_moving"] = m1
            st["traj/speed_rel_cv_moving"] = math.sqrt(max(m2 - m1 * m1, 0.0)) / max(abs(m1), 1e-6)
            st["traj/arm_action_saturation_moving"] = g["sat_move"] / max(g["steps_move"], 1.0)
            st["traj/arm_action_abs_moving"] = g["absa_move"] / max(g["steps_move"], 1.0)
            for k, nm in (("cs", "slow"), ("cf", "fast")):
                n_c = max(g[f"{k}_n"], 1.0)
                st[f"traj/cruise_{nm}_goal_speed"] = g[f"{k}_x"] / n_c
                st[f"traj/cruise_{nm}_head_speed"] = g[f"{k}_y"] / n_c
            for w in DIAG_WINDOWS:
                nw = max(g[f"n_w{w}"], 1.0)
                st[f"traj/dv_rel_w{w}"] = g[f"sum_dv_w{w}"] / nw
                st[f"traj/v_perp_rel_w{w}"] = g[f"sum_vperp_w{w}"] / nw
                st[f"traj/v_par_rel_w{w}"] = g[f"sum_vpar_w{w}"] / nw
            self._vel_stats = {k: v for k, v in st.items() if math.isfinite(v)}  # TensorBoard warns on NaN / inf
            self._tacc.zero_()

            b = self._tblock.cpu().tolist()
            decision = self._traj_curriculum.decide(b[0], b[1], b[2], b[3], self._vel_step_count)
            if decision is not None:
                print(f"[trajectory] curriculum block: waypoint success {b[0]:.0f}/{b[1]:.0f}, "
                      f"static {b[2]:.0f}/{b[3]:.0f} -> {decision}, level {self._traj_curriculum.level:.2f}")
                self._tblock.zero_()
                if decision in ("up", "down"):
                    self._vel_apply_level()

            if self._vel_step_count % self.vel_print_every == 0:
                print(
                    f"[trajectory] step {self._vel_step_count} level {st['traj/level']:.2f} "
                    f"arm x{st['traj/arm_speed_mult']:.2f} | wp succ {st['traj/pass_success_rate']:.2f} "
                    f"reached {st['traj/reached_frac_of_passes']:.2f} abandon {st['traj/abandon_rate']:.2f} | "
                    f"q_pos {st['traj/q_pos']:.2f} q_v {st['traj/q_v']:.2f} |dv|/|vg| {st['traj/dv_rel']:.2f} "
                    f"v_par {st['traj/v_par_rel']:.2f} v_perp {st['traj/v_perp_rel']:.2f} "
                    f"lateral {st['traj/lateral_at_pass'] * 100:.1f} cm | speed head/goal "
                    f"{st['traj/head_speed_moving']:.2f}/{st['traj/goal_speed_moving']:.2f} | static succ "
                    f"{st['static/success_rate']:.2f} | blocks done {st['traj/blocks_completed']:.0f} failed "
                    f"{st['traj/blocks_failed']:.0f} chained {st['traj/chained_frac']:.2f} "
                    f"infeasible {st['traj/infeasible_frac']:.2f} | "
                    f"moving steps {st['traj/frac_steps_moving']:.2f} | vel pen/step "
                    f"{st['traj/vel_penalty_per_moving_step']:.2f} | windows 1/3/5: v_perp "
                    + "/".join(f"{st[f'traj/v_perp_rel_w{w}']:.2f}" for w in DIAG_WINDOWS) + " |dv| "
                    + "/".join(f"{st[f'traj/dv_rel_w{w}']:.2f}" for w in DIAG_WINDOWS)
                    + f" | cruise speed slope {st['traj/cruise_speed_slope']:.2f} corr "
                    f"{st['traj/cruise_speed_corr']:.2f} (n {st['traj/cruise_passes']:.0f}) | v_perp trans/rot "
                    f"{st['traj/v_perp_trans_rel']:.2f}/{st['traj/v_perp_rot_rel']:.2f} omega "
                    f"{st['traj/ang_speed_at_pass']:.2f} rad/s (error {st['traj/omega_error_at_pass']:.2f}) toward-path "
                    f"{st['traj/v_perp_toward_path_cos']:.2f} | omega pen/step "
                    f"{st['traj/omega_penalty_per_moving_step']:.2f} | speed/goal by distance to wp far/mid/near "
                    f"{st['traj/speed_rel_far']:.2f}/{st['traj/speed_rel_mid']:.2f}/{st['traj/speed_rel_near']:.2f} "
                    f"mean {st['traj/speed_rel_mean_moving']:.2f} CV {st['traj/speed_rel_cv_moving']:.2f} | arm |a| "
                    f"{st['traj/arm_action_abs_moving']:.2f} sat {st['traj/arm_action_saturation_moving']:.2f} | cruise "
                    f"goal->head slow {st['traj/cruise_slow_goal_speed']:.2f}->{st['traj/cruise_slow_head_speed']:.2f} "
                    f"fast {st['traj/cruise_fast_goal_speed']:.2f}->{st['traj/cruise_fast_head_speed']:.2f}"
                )
        self.extras.update(self._vel_stats)
