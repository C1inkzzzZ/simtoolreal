"""Actuation-limit test (devlog section 32): the timed task with the arm driven by a scripted controller that knows the
reference, in play only.

The envs are split into groups (env i -> group i % G). Group 0 is the loaded policy unchanged (the matched baseline).
In every other group, while a block moves (phase MOVE, not lost), the arm's 7 actions are replaced by
oracle_control's controller with that group's settings (mode rate / lead T, feed-forward lead, gain); the hand keeps the
policy's actions, and outside MOVE the policy drives the arm as usual (grasp, lift, set pose, end hold). Everything
else is the timed task as trained: same action pipeline (rate limit, drives), blocks, reference and statistics.

Per group, over moving steps, with the definitions of the task's own statistics (phases by the reference's
acceleration along the path, |dv| = |head velocity (velWindow average) - v_ref| at the window centre):
blocks started, lost per block, mean keypoint distance, |dv| accelerating / steady / decelerating, and on
decelerating steps the share of arm actions at the limit (|a| >= 0.99) and the mean |a|. Printed as a table every
printEvery control steps, cumulative.

    task_name=SimToolRealTrajectoryTimedOracle task.name=SimToolRealTrajectoryTimedOracle  (play, fixed level 1)
"""
from typing import Optional, Tuple

from isaacgym import gymtorch  # noqa: F401  (must precede torch)
import torch
from torch import Tensor

from isaacgymenvs.tasks.simtoolreal.oracle_control import (
    arm_actions, dls, group_label, head_jacobian, oracle_groups, rotvec_error,
)
from isaacgymenvs.tasks.simtoolreal.timed_trajectory_env import SimToolRealTrajectoryTimed
from isaacgymenvs.tasks.simtoolreal.trajectory_env import MOVE
from isaacgymenvs.tasks.simtoolreal.trajectory_goals import velocity_window_centre

ACC = ["blocks", "lost", "n_move", "sum_d", "n_acc", "s_acc", "n_std", "s_std", "n_dec", "s_dec", "sat_dec",
       "absa_dec", "sat_move"]
A = {k: i for i, k in enumerate(ACC)}


class SimToolRealTrajectoryTimedOracle(SimToolRealTrajectoryTimed):
    DAMPING = 0.05

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        super().__init__(cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render)
        n, dev = self.num_envs, self.device
        self._o_groups = oracle_groups()
        self._o_G = len(self._o_groups) + 1
        self._o_g = torch.arange(n, device=dev) % self._o_G
        pars = torch.tensor([(0.0, 0, 0.0)] + [tuple(map(float, p)) for p in self._o_groups], device=dev)
        self._o_T = pars[self._o_g, 0]
        self._o_ff = pars[self._o_g, 1]
        self._o_kp = pars[self._o_g, 2]
        self._o_jac = None
        self._o_acc = torch.zeros(self._o_G, len(ACC), device=dev, dtype=torch.float64)
        self._o_prev_move = torch.zeros(n, dtype=torch.bool, device=dev)
        self._o_steps = 0
        self._o_print = int(self.cfg["env"].get("velocity", {}).get("printEvery", 400))
        print(f"[oracle] {self._o_G} groups over {n} envs (~{n // self._o_G} each): "
              + "; ".join(f"{g}: {group_label(g, self._o_groups)}" for g in range(self._o_G)))

    # ------------------------------------------------------------------------------------------------------------------
    def _oracle_arm(self) -> Tensor:
        if self._o_jac is None:
            self._o_jac = gymtorch.wrap_tensor(self.gym.acquire_jacobian_tensor(self.sim, "robot"))
            print(f"[oracle] jacobian {tuple(self._o_jac.shape)}, link {self.palm_handle} (row {self.palm_handle - 1})")
        self.gym.refresh_jacobian_tensors(self.sim)
        n, dev, dt = self.num_envs, self.device, self.control_dt
        j_link = self._o_jac[:, self.palm_handle - 1, :, :7]  # fixed base: row = body index - 1
        p_link = self.rigid_body_states[:, self.palm_handle, 0:3]
        j = head_jacobian(j_link, self.head_pos - p_link)
        tau = self._tau()
        ref = self._ref(tau)  # where the head and tool should be after this step
        ref_ff = self._ref(tau + self._o_ff * dt)
        rows = torch.arange(n, device=dev)
        w_ff = self.traj_omega[rows, ref_ff["k"].clamp(max=self.traj_omega.shape[1] - 1)]
        kp = self._o_kp.unsqueeze(-1)
        x = torch.cat([ref_ff["vel"] + kp * (ref["head"] - self.head_pos),
                       w_ff + kp * rotvec_error(ref["quat"], self.object_rot)], dim=-1)
        qdot = dls(j, x, self.DAMPING)
        q = self.arm_hand_dof_pos[:, :7]
        base = q if self.use_relative_control else self.prev_targets[:, :7]
        rate = float(self.arm_moving_average * self.hand_dof_speed_scale)
        return arm_actions(qdot, q, base, rate, dt, self._o_T)

    def _o_ready(self) -> bool:
        return self._traj_ready() and hasattr(self, "_o_acc")  # not during the base class's __init__

    def pre_physics_step(self, actions, joint_pos_targets: Optional[Tensor] = None):
        if self._o_ready():
            actions = actions.to(self.device).clone()
            use = (self.phase == MOVE) & ~self.traj_lost & (self._o_g > 0)
            if bool(use.any()):
                actions[:, :7] = torch.where(use.unsqueeze(-1), self._oracle_arm(), actions[:, :7])
        return super().pre_physics_step(actions, joint_pos_targets)

    # ------------------------------------------------------------------------------------------------------------------
    def compute_kuka_reward(self) -> Tuple[Tensor, Tensor]:
        if not self._o_ready():
            return super().compute_kuka_reward()
        dt = self.control_dt
        is_move = self.phase == MOVE
        tau = self._tau()
        tan = self._ref(tau)["tan"]
        a_ref = ((self._ref(tau + dt)["vel"] - self._ref((tau - dt).clamp(min=0.0))["vel"]) * tan).sum(-1) / (2 * dt)
        centre = velocity_window_centre(self._head_hist_n, self.traj_vel_window, self.tm_legacy_centre)
        tau_v = (self.traj_clock.float() - centre).clamp(min=0.0) * dt
        dv = (self.head_vel - self._ref(tau_v)["vel"]).norm(dim=-1)
        kp_dist = (self.keypoints_max_dist_fixed_size if self.cfg["env"]["fixedSizeKeypointReward"]
                   else self.keypoints_max_dist)
        lost_before = self.traj_lost.clone()
        out = super().compute_kuka_reward()

        mv = is_move.double()
        acc, std, dec = (mv * (a_ref > 1.0).double(), mv * (a_ref.abs() <= 1.0).double(),
                         mv * (a_ref < -1.0).double())
        a_arm = self.actions[:, :7].abs()
        sat = (a_arm >= 0.99).double().mean(-1)
        dvd = dv.double()
        vals = torch.stack([
            (is_move & ~self._o_prev_move).double(), (is_move & self.traj_lost & ~lost_before).double(), mv,
            mv * kp_dist.double(), acc, acc * dvd, std, std * dvd, dec, dec * dvd, dec * sat,
            dec * a_arm.mean(-1).double(), mv * sat,
        ], dim=-1)
        self._o_acc.index_add_(0, self._o_g, vals)
        self._o_prev_move = is_move.clone()
        self._o_steps += 1
        if self._o_steps % self._o_print == 0:
            self._o_report()
        return out

    def _o_report(self):
        t = self._o_acc.cpu().tolist()
        lines = [f"[oracle] step {self._o_steps}, cumulative per group (level {self._traj_curriculum.level:.2f}):",
                 "[oracle]  g | controller                               | blocks | lost/block | d cm  | |dv| acc / std / dec "
                 "(m/s)  | dec steps | arm sat dec | |a| dec | sat move"]
        for g in range(self._o_G):
            r = t[g]

            def div(a, b):
                return a / b if b > 0 else float("nan")
            lines.append(
                f"[oracle] {g:2d} | {group_label(g, self._o_groups):40s} | {int(r[A['blocks']]):6d} | "
                f"{div(r[A['lost']], r[A['blocks']]):10.3f} | {100 * div(r[A['sum_d']], r[A['n_move']]):5.2f} | "
                f"{div(r[A['s_acc']], r[A['n_acc']]):.3f} / {div(r[A['s_std']], r[A['n_std']]):.3f} / "
                f"{div(r[A['s_dec']], r[A['n_dec']]):.3f}     | {int(r[A['n_dec']]):9d} | "
                f"{div(r[A['sat_dec']], r[A['n_dec']]):11.2f} | {div(r[A['absa_dec']], r[A['n_dec']]):7.2f} | "
                f"{div(r[A['sat_move']], r[A['n_move']]):8.2f}")
        print("\n".join(lines), flush=True)
