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

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv

PREDEFINED_ROBOT_CONFIGS = [
    # kneel crawl
    {
        "root_pos": torch.tensor([0.0, 0.0, 0.4170]),
        "root_quat": torch.tensor([0.6715, -0.3397, 0.3179, 0.5768]),
        "joint_pos": torch.tensor(
            [
                -1.3988,
                -0.9743,
                0.2347,
                -0.0472,
                0.1104,
                -0.0753,
                -0.1368,
                0.1434,
                0.5236,
                2.3527,
                2.0366,
                -1.0769,
                -1.2516,
                -0.2266,
                -0.5755,
                0.2272,
                -0.8676,
                -0.0760,
                0.1666,
                -0.8426,
                0.8449,
                0.0000,
                0.0000,
                -1.1421,
                -1.4005,
                -0.6266,
                0.7371,
            ]
        ),
    },
    {
        "root_pos": torch.tensor([0.0, 0.0, 0.4237]),
        "root_quat": torch.tensor([0.7082, -0.3566, 0.2745, 0.5440]),
        "joint_pos": torch.tensor(
            [
                -0.4537,
                -1.0579,
                0.1284,
                0.1628,
                0.3304,
                0.0824,
                0.0305,
                0.1059,
                0.5239,
                1.5182,
                1.9549,
                -0.8800,
                -0.9296,
                0.1750,
                0.3961,
                0.4483,
                -0.3221,
                -0.0292,
                -0.0399,
                -0.3301,
                0.6427,
                0.0184,
                0.0569,
                -1.3025,
                -1.4179,
                -0.4513,
                0.5090,
            ]
        ),
    },
    {
        "root_pos": torch.tensor([0.0, 0.0, 0.4444]),
        "root_quat": torch.tensor([0.6736, -0.2087, 0.3126, 0.6364]),
        "joint_pos": torch.tensor(
            [
                -0.9910,
                -1.3000,
                -0.0230,
                -0.0494,
                0.0837,
                0.1529,
                -0.1368,
                0.4650,
                0.5238,
                2.1064,
                2.5231,
                -0.9421,
                -1.2685,
                0.0364,
                -0.5753,
                -0.0093,
                -0.1466,
                -0.0305,
                -0.0973,
                -0.7164,
                0.7757,
                0.0234,
                -0.1319,
                -0.5327,
                -0.8287,
                -0.2389,
                0.5041,
            ]
        ),
    },
    # military crawl
    # {
    #     "root_pos": torch.tensor([0.0, 0.0, 0.15]),
    #     "root_quat": torch.tensor([0.2437, -0.6755, 0.3110, 0.6226]),
    #     "joint_pos": torch.tensor(
    #         [
    #             -0.2598,
    #             -0.2433,
    #             -0.0558,
    #             -0.0711,
    #             0.0197,
    #             0.0222,
    #             -0.1565,
    #             0.1525,
    #             -0.0907,
    #             0.4973,
    #             0.4540,
    #             0.7376,
    #             0.6267,
    #             -0.1658,
    #             -0.2567,
    #             0.2691,
    #             -0.2808,
    #             -0.1289,
    #             0.2051,
    #             0.9665,
    #             -0.9257,
    #             0.0000,
    #             0.0000,
    #             -2.6180,
    #             -2.6180,
    #             -0.2939,
    #             0.0126,
    #         ]
    #     ),
    # },
    # {
    #     "root_pos": torch.tensor([0.0, 0.0, 0.15]),
    #     "root_quat": torch.tensor([0.1466, -0.5554, 0.4216, 0.7016]),
    #     "joint_pos": torch.tensor(
    #         [
    #             -1.4534,
    #             0.0298,
    #             -0.3278,
    #             0.4996,
    #             -0.3778,
    #             -0.5019,
    #             0.1071,
    #             -0.3119,
    #             -0.0536,
    #             2.2003,
    #             0.3200,
    #             -0.5887,
    #             -0.4703,
    #             -0.5240,
    #             0.4441,
    #             0.5709,
    #             -0.6557,
    #             -0.1567,
    #             0.0377,
    #             -0.2074,
    #             -0.5801,
    #             0.0101,
    #             0.0879,
    #             -2.5914,
    #             -2.5237,
    #             -0.1731,
    #             -0.2539,
    #         ]
    #     ),
    # },
    # {
    #     "root_pos": torch.tensor([0.0, 0.0, 0.15]),
    #     "root_quat": torch.tensor([0.3492, -0.6647, 0.2057, 0.6276]),
    #     "joint_pos": torch.tensor(
    #         [
    #             0.0405,
    #             -0.6830,
    #             0.1896,
    #             0.1812,
    #             -0.8231,
    #             0.5240,
    #             -0.0811,
    #             -0.6475,
    #             -0.1714,
    #             0.2902,
    #             1.6614,
    #             -0.5320,
    #             -0.3424,
    #             -0.2096,
    #             -0.1665,
    #             0.7975,
    #             -0.4568,
    #             -0.2052,
    #             0.1191,
    #             0.4994,
    #             -0.1922,
    #             0.0137,
    #             0.0124,
    #             -2.4343,
    #             -2.6189,
    #             -0.0039,
    #             -0.4228,
    #         ]
    #     ),
    # },
]


def reset_robot_to_predefined_configs_v2(
    env: BaseEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    randomize_pose: bool = False,
    randomize_vel: bool = False,
    pose_range: dict[str, tuple[float, float]] = None,
    vel_range_root: dict[str, tuple[float, float]] = None,
    pos_range_joints: tuple[float, float] = None,
    vel_range_joints: tuple[float, float] = None,
):
    """Reset the robot to predefined root poses and joint positions with optional randomization."""
    asset: Articulation = env.scene[asset_cfg.name]
    num_envs = len(env_ids)
    num_presets = len(PREDEFINED_ROBOT_CONFIGS)

    # Pick one config per env
    rand_idx = torch.randint(0, num_presets, (num_envs,), device=asset.device)

    if asset_cfg.joint_ids != slice(None):
        iter_env_ids = env_ids[:, None]
    else:
        iter_env_ids = env_ids

    root_positions = []
    root_orientations = []
    joint_positions = []

    for i, env_idx in enumerate(env_ids):
        cfg = PREDEFINED_ROBOT_CONFIGS[rand_idx[i].item()]
        root_pos = cfg["root_pos"].to(asset.device) + env.scene.env_origins[env_idx]
        root_positions.append(root_pos)

        root_quat = cfg["root_quat"].to(asset.device)
        root_orientations.append(root_quat)

        joint_pos = cfg["joint_pos"].to(asset.device)
        joint_positions.append(joint_pos)

    root_pos = torch.stack(root_positions)
    root_quat = torch.stack(root_orientations)
    joint_pos = torch.stack(joint_positions)

    # Pose randomization (root position/orientation)
    if randomize_pose and pose_range is not None:
        # Position delta
        low = torch.tensor([pose_range.get(ax, (0.0, 0.0))[0] for ax in ["x", "y", "z"]], device=asset.device)
        high = torch.tensor([pose_range.get(ax, (0.0, 0.0))[1] for ax in ["x", "y", "z"]], device=asset.device)
        pos_delta = math_utils.sample_uniform(low, high, (num_envs, 3), device=asset.device)
        root_pos += pos_delta

        # Orientation delta
        roll_delta = math_utils.sample_uniform(
            pose_range.get("roll", (0.0, 0.0))[0],
            pose_range.get("roll", (0.0, 0.0))[1],
            (num_envs,),
            device=asset.device,
        )
        pitch_delta = math_utils.sample_uniform(
            pose_range.get("pitch", (0.0, 0.0))[0],
            pose_range.get("pitch", (0.0, 0.0))[1],
            (num_envs,),
            device=asset.device,
        )
        yaw_delta = math_utils.sample_uniform(
            pose_range.get("yaw", (0.0, 0.0))[0], pose_range.get("yaw", (0.0, 0.0))[1], (num_envs,), device=asset.device
        )
        quat_delta = math_utils.quat_from_euler_xyz(roll_delta, pitch_delta, yaw_delta)
        root_quat = math_utils.quat_mul(root_quat, quat_delta)

    # Joint position randomization (单独判断)
    if pos_range_joints is not None:
        joint_pos *= math_utils.sample_uniform(
            pos_range_joints[0], pos_range_joints[1], joint_pos.shape, joint_pos.device
        )

    # Velocity randomization
    if randomize_vel:
        if vel_range_root:
            low = torch.tensor(
                [vel_range_root.get(ax, (0.0, 0.0))[0] for ax in ["x", "y", "z", "roll", "pitch", "yaw"]],
                device=asset.device,
            )
            high = torch.tensor(
                [vel_range_root.get(ax, (0.0, 0.0))[1] for ax in ["x", "y", "z", "roll", "pitch", "yaw"]],
                device=asset.device,
            )
            root_vel = math_utils.sample_uniform(low, high, (num_envs, 6), device=asset.device)
        else:
            root_vel = torch.zeros((num_envs, 6), device=asset.device)
        joint_vel = math_utils.sample_uniform(
            vel_range_joints[0], vel_range_joints[1], joint_pos.shape, joint_pos.device
        )
    else:
        root_vel = torch.zeros((num_envs, 6), device=asset.device)
        joint_vel = torch.zeros_like(joint_pos)

    # Clamp joint positions/velocities
    joint_pos_limits = asset.data.soft_joint_pos_limits[iter_env_ids, asset_cfg.joint_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    joint_vel_limits = asset.data.soft_joint_vel_limits[iter_env_ids, asset_cfg.joint_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    # Write to simulation
    asset.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.write_root_pose_to_sim(torch.cat([root_pos, root_quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)
