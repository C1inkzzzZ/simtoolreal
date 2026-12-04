"""Force-task evaluation environments (README section 29). Evaluation only: never used for training.

Both add a fixture under the strike's contact point P in every env (finetune_velocity/force_eval/assets):
  gauge  a plate on a vertical spring + damper (prismatic joint, position drive K, C); the support force comes from the
         joint state, so the impulse is J = -K * sum(x) * dt - C * (x_end - x_start) (section 29.1)
  nail   a nail on a vertical prismatic joint held by a velocity drive with force limit F_hold (holds up to F_hold)
The fixture's joint comes after the robot's 29 in each env, so the env's tensors for the robot are unchanged; its
drive targets stay at their default 0.

cfg["env"]["strikeEval"] (set by finetune_velocity/force_eval/run_strike_eval.py):
  fixture: "gauge" | "nail"; contact: [x, y, z] (env frame); K, C (gauge); hold (nail)
  head_offset: [x, 0, 0], the hammer's head point in the object frame (timed task)
  ref: the strike reference for the timed task (start pose and per-step waypoints, see run_strike_eval.py)

Goals are the env's fixed goal states (the DexToolBench mechanism, set by the runner): the lift pose (DexToolBench
swing_down's first goal), approach poses that keep the hammer >= 5 cm above the fixture (strike.approach_goals), the
strike's top pose, and for the released model poses along the swing. Unlike DexToolBench, the goal index stops at the
last goal (no wrap-around to the first goal) and reaching the last goal does not end the episode.
SimToolRealStrikeEval: the released model (pose goals only).
SimToolRealTrajectoryTimedStrikeEval: v4 / v4.1. All fixed goals up to the top pose are plain static goals; the top
pose is the set pose of a block whose time-indexed reference is the strike (instead of a sampled trajectory); when the
tool is held there, the clock starts; at the end of the schedule the goal stays at the end stop.
"""
import os

from isaacgym import gymapi  # noqa: F401  (must precede torch)
import torch
from torch import Tensor

from isaacgymenvs.tasks.simtoolreal.env import SimToolReal
from isaacgymenvs.tasks.simtoolreal.timed_trajectory_env import SimToolRealTrajectoryTimed
from isaacgymenvs.tasks.simtoolreal.trajectory_env import END, MOVE, PLAIN, SET
from isaacgymenvs.tasks.simtoolreal.velocity_goals import quat_rotate_xyzw

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "finetune_velocity", "force_eval", "assets")
FIXTURE_URDF = {"gauge": "gauge_plate.urdf", "nail": "nail_test.urdf"}
NAIL_DAMPING = 1.0e4


class StrikeFixtureMixin:
    """The fixture actor and its joint, and the goal sequence that stops at its last goal (both evaluation envs)."""

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)
        assert self.cfg["env"]["useFixedGoalStates"], "the strike evaluation gives its goals as fixed goal states"
        # never end the episode on a count of reached goals (the base env does at len(fixed goals))
        self.max_consecutive_successes = 10 ** 9

    def _strike_cfg(self) -> dict:
        return dict(self.cfg["env"]["strikeEval"])

    def _reset_target(self, env_ids: Tensor, reset_buf_idxs=None, tensor_reset=True, is_first_goal=True) -> None:
        """SimToolReal._reset_target for fixed goal states, with the goal index clamped at the last goal instead of
        wrapping around (DexToolBench ends the episode there; here the strike's last pose stays the goal)."""
        if len(env_ids) > 0 and reset_buf_idxs is None and tensor_reset:
            idx = self.successes[env_ids].long().clamp(max=len(self.trajectory_states) - 1)
            self.goal_states[env_ids, 0:7] = self.trajectory_states[idx, 0:7].to(self.goal_states.dtype)
            gi = self.goal_object_indices[env_ids]
            self.root_state_tensor[gi, 0:7] = self.goal_states[env_ids, 0:7]
            self.root_state_tensor[gi, 7:13] = 0.0
        self.deferred_set_actor_root_state_tensor_indexed([self.goal_object_indices[env_ids]])

    def _load_additional_assets(self, object_asset_root, arm_pose):
        rb, shapes = super()._load_additional_assets(object_asset_root, arm_pose)
        sc = self._strike_cfg()
        o = gymapi.AssetOptions()
        o.fix_base_link = True
        o.disable_gravity = True
        self._fixture_asset = self.gym.load_asset(self.sim, os.path.abspath(FIXTURE_DIR), FIXTURE_URDF[sc["fixture"]], o)
        self._fixture_handles = []
        return (rb + self.gym.get_asset_rigid_body_count(self._fixture_asset),
                shapes + self.gym.get_asset_rigid_shape_count(self._fixture_asset))

    def _create_additional_objects(self, env_ptr, env_idx, object_asset_idx):
        super()._create_additional_objects(env_ptr, env_idx, object_asset_idx)
        sc = self._strike_cfg()
        pose = gymapi.Transform(p=gymapi.Vec3(*[float(v) for v in sc["contact"]]))
        h = self.gym.create_actor(env_ptr, self._fixture_asset, pose, "strike_fixture", env_idx, 0, 0)
        props = self.gym.get_actor_dof_properties(env_ptr, h)
        props["friction"][0] = 0.0
        if sc["fixture"] == "gauge":
            props["driveMode"][0] = gymapi.DOF_MODE_POS
            props["stiffness"][0] = float(sc["K"])
            props["damping"][0] = float(sc["C"])
            props["effort"][0] = 1.0e4
        else:
            props["driveMode"][0] = gymapi.DOF_MODE_VEL
            props["stiffness"][0] = 0.0
            props["damping"][0] = NAIL_DAMPING
            props["effort"][0] = float(sc["hold"])
        self.gym.set_actor_dof_properties(env_ptr, h, props)
        if env_idx == 0:
            self.fixture_dof_in_env = self.gym.get_actor_dof_index(env_ptr, h, 0, gymapi.DOMAIN_ENV)
        self._fixture_handles.append(h)

    def fixture_state(self) -> Tensor:
        """(num_envs, 2): the fixture joint's position (m, 0 at rest, negative = pushed down) and velocity."""
        return self.dof_state.view(self.num_envs, -1, 2)[:, self.fixture_dof_in_env]


class SimToolRealStrikeEval(StrikeFixtureMixin, SimToolReal):
    """The released SimToolReal model on a strike given as fixed pose goals."""


class SimToolRealTrajectoryTimedStrikeEval(StrikeFixtureMixin, SimToolRealTrajectoryTimed):
    """v4 / v4.1 on a strike given as the time-indexed reference."""

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)
        # SimToolRealVelocity turns its goal logic off when fixed goal states are given (vel_enabled False: DexToolBench
        # evaluation, all goals static). Here the block logic is needed for the strike, so it is turned back on; which
        # goals are static and which one starts the strike is decided by reset_target_pose below.
        self.vel_enabled = True
        sc = self._strike_cfg()
        dev = self.device
        self.head_offset[:] = torch.tensor(sc["head_offset"], dtype=torch.float, device=dev)
        r = sc["ref"]
        self._sr = {k: torch.tensor(r[k], dtype=torch.float, device=dev) for k in
                    ("start_pos", "start_quat", "wp_pos", "wp_quat", "wp_vel", "wp_tan", "wp_head", "wp_s", "wp_time")}
        n = self._sr["wp_pos"].shape[0]
        K = self.traj_pos.shape[1]
        assert n <= K, f"strike reference has {n} waypoints, more than k_max {K}"
        self._sr_n = n
        # the last fixed goal is the strike's top pose (the block's set pose); the ones before it are static goals
        self._top_index = len(self.trajectory_states) - 1
        top = self.trajectory_states[self._top_index].to(dev).float()
        assert torch.allclose(top[:3], self._sr["start_pos"], atol=1e-4), "last fixed goal must be the top pose"
        print(f"[strike eval] timed reference: {n} waypoints over {r['wp_time'][-1]:.2f} s, head offset "
              f"{sc['head_offset']}, {self._top_index} static goals before the top pose")

    def _sample_blocks(self, sel: Tensor, chained: bool) -> Tensor:
        """The strike instead of a sampled block (sel are at their set pose = the strike's top pose)."""
        if not hasattr(self, "_sr"):  # during construction
            return super()._sample_blocks(sel, chained)
        if len(sel) == 0:
            return sel
        n, sr = self._sr_n, self._sr
        for name, buf in (("wp_pos", self.traj_pos), ("wp_quat", self.traj_quat), ("wp_vel", self.traj_vel),
                          ("wp_tan", self.traj_tan), ("wp_head", self.traj_head), ("wp_s", self.traj_s)):
            buf[sel, :n] = sr[name]
            buf[sel, n:] = sr[name][-1]
        self.traj_n[sel] = n
        self.traj_idx[sel] = 0
        self.traj_peak[sel] = sr["wp_vel"].norm(dim=-1).max()
        self.traj_omega[sel] = 0.0
        self.traj_block_level[sel] = 1.0
        self.goal_states[sel, 0:3] = sr["start_pos"]
        self.goal_states[sel, 3:7] = sr["start_quat"]
        self.traj_start_pos[sel] = sr["start_pos"]
        self.traj_start_quat[sel] = sr["start_quat"]
        self.traj_start_head[sel] = sr["start_pos"] + quat_rotate_xyzw(sr["start_quat"].expand(len(sel), 4),
                                                                       self.head_offset[sel])
        self.traj_time[sel, :n] = sr["wp_time"]
        self.traj_time[sel, n:] = sr["wp_time"][-1]
        self.traj_T[sel] = sr["wp_time"][-1]
        return sel

    def reset_target_pose(self, env_ids: Tensor, reset_buf_idxs=None, tensor_reset=True, is_first_goal=True) -> None:
        if not hasattr(self, "_sr") or not tensor_reset or reset_buf_idxs is not None or len(env_ids) == 0:
            return super().reset_target_pose(env_ids, reset_buf_idxs, tensor_reset=tensor_reset,
                                             is_first_goal=is_first_goal)
        ids = env_ids.long()
        if is_first_goal:  # the lift pose (fixed goal 0), a plain static goal
            SimToolReal.reset_target_pose(self, ids, None, tensor_reset=True, is_first_goal=True)
            self._set_static(ids)
            self.phase[ids] = PLAIN
            return
        ph = self.phase[ids].clone()
        plain = ids[ph == PLAIN]
        if len(plain) > 0:  # the next fixed goal (index = success count); the last one is the strike's set pose
            SimToolReal.reset_target_pose(self, plain, None, tensor_reset=True, is_first_goal=False)
            self._set_static(plain)
            at_top = plain[self.successes[plain].long() >= self._top_index]
            if len(at_top) > 0:
                self._sample_blocks(at_top, chained=False)
                self.phase[at_top] = SET
                self._write_goal_actor(at_top)
        rest = ids[(ph == SET) | (ph == MOVE)]
        if len(rest) > 0:  # SET reached: start the clock; MOVE done (end of schedule or lost): the end stop
            super().reset_target_pose(rest, None, tensor_reset=True, is_first_goal=False)
        end_done = ids[ph == END]
        if len(end_done) > 0:  # stay at the end stop (no further blocks in the evaluation)
            self._set_goal(end_done, self.goal_states[end_done, 0:3].clone(), self.goal_states[end_done, 3:7].clone(),
                           torch.zeros(len(end_done), 3, device=self.device), END)
