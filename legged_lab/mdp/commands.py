# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

import isaaclab.utils.math as math_utils
import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg

from legged_lab.utils import crawl_yaw_quat


class CustomVelocityCommand(UniformVelocityCommand):
    """
    自定义命令生成器：
    - 继承自 Isaac Lab 的 UniformVelocityCommand。
    - 在 _resample_command() 中根据站立/行走状态动态修改 phase_ratio_target。
    """

    cfg: UniformVelocityCommandCfg

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.phase_ratio_target = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        self.phase_ratio = torch.zeros_like(self.phase_ratio_target)

        self.gait_cycle_target = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.gait_cycle = torch.zeros_like(self.gait_cycle_target)

    def _resample_command(self, env_ids):
        """在重采样命令时更新目标相位比例"""
        super()._resample_command(env_ids)

        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        moving_env_ids = (~self.is_standing_env).nonzero(as_tuple=False).flatten()

        if len(standing_env_ids) > 0:
            self.phase_ratio_target[standing_env_ids, 0] = 0.0
            self.phase_ratio_target[standing_env_ids, 1] = 0.0
            self.gait_cycle_target[standing_env_ids] = 1.0

        if len(moving_env_ids) > 0:
            speed = torch.norm(self.vel_command_b[moving_env_ids, :], dim=-1)

            walk_env_ids = moving_env_ids[speed < 1.2]
            run_env_ids = moving_env_ids[speed >= 1.2]

            if len(walk_env_ids) > 0:
                self.phase_ratio_target[walk_env_ids, 0] = 0.38
                self.phase_ratio_target[walk_env_ids, 1] = 0.38
                self.gait_cycle_target[walk_env_ids] = 0.85
            if len(run_env_ids) > 0:
                self.phase_ratio_target[run_env_ids, 0] = 0.6
                self.phase_ratio_target[run_env_ids, 1] = 0.6
                self.gait_cycle_target[run_env_ids] = 0.64

    def _update_command(self):
        """在每个仿真 step 调用，用于更新命令与平滑相位"""
        super()._update_command()

        # EMA平滑过渡：alpha 控制平滑程度
        alpha = 0.1
        self.phase_ratio = (1 - alpha) * self.phase_ratio + alpha * self.phase_ratio_target
        self.gait_cycle = (1 - alpha) * self.gait_cycle + alpha * self.gait_cycle_target


class CrawlVelocityCommand(UniformVelocityCommand):
    cfg: UniformVelocityCommandCfg

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # get marker location
        # -- base state
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_yaw = math_utils.quat_rotate_inverse(
            crawl_yaw_quat(self.robot.data.root_quat_w), self.robot.data.root_lin_vel_w[:, :3]
        )
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(vel_yaw[:, :2])
        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # scale
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0

        # direction in local yaw plane
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat_local = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)

        # ---- use yaw-only projection, same as reward ----
        yaw_quat = crawl_yaw_quat(self.robot.data.root_quat_w)

        # combine (yaw frame + local arrow)
        arrow_quat = math_utils.quat_mul(yaw_quat, arrow_quat_local)

        return arrow_scale, arrow_quat
