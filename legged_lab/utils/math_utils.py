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
import torch


@torch.jit.script
def normalize(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Normalizes a given input tensor to unit length.

    Args:
        x: Input tensor of shape (N, dims).
        eps: A small value to avoid division by zero. Defaults to 1e-9.

    Returns:
        Normalized tensor of shape (N, dims).
    """
    return x / x.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)


@torch.jit.script
def crawl_yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """
    Extract the yaw component of a quaternion robustly using a forward axis projection.

    Args:
        quat: (...,4) quaternion in wxyz
        forward_local: (3,) local forward axis in robot body frame (default [0,1,0] for standing)

    Returns:
        quat_yaw: (...,4) yaw-only quaternion in wxyz
    """
    forward_local = torch.tensor([0.0, 0.0, 1.0], device=quat.device)
    shape = quat.shape
    q = quat.view(-1, 4)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # rotation matrix
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(-1, 3, 3)

    # world forward vector
    fw = R @ forward_local

    # project to xy-plane
    yaw = torch.atan2(fw[:, 1], fw[:, 0])

    # convert to quaternion
    quat_yaw = torch.zeros_like(q)
    quat_yaw[:, 0] = torch.cos(yaw / 2)
    quat_yaw[:, 3] = torch.sin(yaw / 2)

    quat_yaw = normalize(quat_yaw)
    return quat_yaw.view(shape)


@torch.jit.script
def crawl_x_axis_vector_w(quat: torch.Tensor) -> torch.Tensor:
    x_axis_local = torch.tensor([1.0, 0.0, 0.0], device=quat.device)
    q = quat.view(-1, 4)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # rotation matrix
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(-1, 3, 3)

    # world forward vector
    fw = R @ x_axis_local

    return fw
