from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _sample_random_tensor(
    like: torch.Tensor,
    distribution_params: tuple[float, float],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    if distribution == "uniform":
        low, high = distribution_params
        return torch.empty_like(like).uniform_(low, high)
    if distribution == "log_uniform":
        low, high = distribution_params
        if low <= 0 or high <= 0:
            raise ValueError("log_uniform 分布要求 effort_limit_distribution_params 全为正数。")
        log_low = torch.log(torch.tensor(low, device=like.device, dtype=like.dtype))
        log_high = torch.log(torch.tensor(high, device=like.device, dtype=like.dtype))
        return torch.exp(torch.empty_like(like).uniform_(log_low.item(), log_high.item()))
    if distribution == "gaussian":
        mean, std = distribution_params
        return torch.empty_like(like).normal_(mean, std)
    raise ValueError(f"不支持的 distribution: {distribution}")


def _apply_operation(
    base: torch.Tensor,
    distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    sampled = _sample_random_tensor(base, distribution_params, distribution)
    if operation == "add":
        return base + sampled
    if operation == "scale":
        return base * sampled
    if operation == "abs":
        return sampled
    raise ValueError(f"不支持的 operation: {operation}")


def randomize_joint_effort_limits(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    effort_limit_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """随机化关节的仿真力矩上限。

    说明：
    - 该函数面向 implicit actuator 使用场景。
    - 推荐配合 ``mode="startup"`` 使用，避免在 ``scale`` 模式下重复叠乘。
    """

    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    default_attr = "_domain_rand_default_joint_effort_limits"
    if not hasattr(asset, default_attr):
        setattr(asset, default_attr, asset.data.joint_effort_limits.clone())
    default_effort_limits: torch.Tensor = getattr(asset, default_attr)

    randomized_limits = _apply_operation(
        default_effort_limits.clone(),
        effort_limit_distribution_params,
        operation=operation,
        distribution=distribution,
    )
    randomized_limits = torch.clamp(randomized_limits, min=1.0e-6)
    asset.write_joint_effort_limit_to_sim(
        randomized_limits[env_ids[:, None], joint_ids],
        joint_ids=joint_ids,
        env_ids=env_ids,
    )
