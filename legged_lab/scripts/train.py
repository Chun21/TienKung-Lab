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

import argparse
import os
import sys

from isaaclab.app import AppLauncher

from legged_lab.utils import task_registry
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Ensure training logs are flushed promptly, especially under torchrun / multi-process launches.
for stream_name in ("stdout", "stderr"):
    stream = getattr(sys, stream_name, None)
    if stream is not None and hasattr(stream, "reconfigure"):
        stream.reconfigure(line_buffering=True, write_through=True)

# Isaac Sim's headless kit enables renderer multi-GPU by default. Under torchrun this means each
# process may reserve memory on *all* visible GPUs, which can easily OOM during startup. For
# distributed headless training we disable renderer mGPU unless the user explicitly overrides it.
if getattr(args_cli, "distributed", False) and getattr(args_cli, "headless", False):
    existing_kit_args = getattr(args_cli, "kit_args", "") or ""
    if "/renderer/multiGpu/" not in existing_kit_args:
        mgpu_disable_args = (
            "--/renderer/multiGpu/enabled=false "
            "--/renderer/multiGpu/autoEnable=false "
            "--/renderer/multiGpu/maxGpuCount=1"
        )
        args_cli.kit_args = f"{existing_kit_args} {mgpu_disable_args}".strip()
        print(f"[INFO] Added kit_args for distributed headless training: {mgpu_disable_args}", flush=True)

# Start camera rendering
if "sensor" in args_cli.task:
    args_cli.enable_cameras = True


def _parse_physical_gpu_list_from_env() -> list[int] | None:
    """Return an explicit physical GPU mapping for distributed runs.

    Usage:

        unset CUDA_VISIBLE_DEVICES
        export ISAACLAB_PHYSICAL_GPUS=1,2,5,6
        python -m torch.distributed.run --nproc_per_node=4 ...

    Why not use CUDA_VISIBLE_DEVICES? Isaac Sim / Omniverse uses physical GPU indices for
    active_gpu / physics_gpu, while CUDA_VISIBLE_DEVICES remaps CUDA ordinals seen by PyTorch.
    In distributed training this mismatch can lead to hangs, invalid device ordinals or CUDA
    context failures. Therefore we support an explicit physical GPU list and require leaving
    CUDA_VISIBLE_DEVICES unset when this mapping is used.
    """

    env_value = os.getenv("ISAACLAB_PHYSICAL_GPUS", "").strip()
    if not env_value:
        return None

    cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible_devices:
        raise RuntimeError(
            "ISAACLAB_PHYSICAL_GPUS and CUDA_VISIBLE_DEVICES cannot be used together. "
            "Please unset CUDA_VISIBLE_DEVICES and keep only ISAACLAB_PHYSICAL_GPUS."
        )

    try:
        gpu_ids = [int(token.strip()) for token in env_value.split(",") if token.strip()]
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid ISAACLAB_PHYSICAL_GPUS={env_value!r}. Expected a comma-separated list of GPU indices."
        ) from exc

    if not gpu_ids:
        raise RuntimeError("ISAACLAB_PHYSICAL_GPUS is set but empty after parsing.")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise RuntimeError(f"ISAACLAB_PHYSICAL_GPUS contains duplicates: {env_value!r}.")

    return gpu_ids


def _get_physical_gpu_id_for_local_rank(physical_gpu_ids: list[int] | None) -> int | None:
    if physical_gpu_ids is None:
        return None

    logical_local_rank = int(os.getenv("LOCAL_RANK", "0")) + int(os.getenv("JAX_LOCAL_RANK", "0"))
    if logical_local_rank >= len(physical_gpu_ids):
        raise RuntimeError(
            f"LOCAL_RANK={logical_local_rank} is out of range for ISAACLAB_PHYSICAL_GPUS={physical_gpu_ids}."
        )
    return physical_gpu_ids[logical_local_rank]


def _maybe_patch_app_launcher_for_physical_gpu_map(physical_gpu_ids: list[int] | None):
    if physical_gpu_ids is None or not getattr(args_cli, "distributed", False):
        return

    original_resolve_device_settings = AppLauncher._resolve_device_settings

    def _resolve_device_settings_with_physical_gpu_map(self, launcher_args: dict):
        original_resolve_device_settings(self, launcher_args)

        if not launcher_args.get("distributed", False):
            return

        physical_gpu_id = _get_physical_gpu_id_for_local_rank(physical_gpu_ids)
        if physical_gpu_id is None or physical_gpu_id == self.device_id:
            return

        logical_gpu_id = self.device_id
        self.device_id = physical_gpu_id
        launcher_args["physics_gpu"] = physical_gpu_id
        launcher_args["active_gpu"] = physical_gpu_id
        print(
            "[INFO][GPUMap] Remapped Isaac Sim GPU "
            f"from logical local_rank {logical_gpu_id} to physical GPU {physical_gpu_id} "
            f"based on ISAACLAB_PHYSICAL_GPUS={','.join(map(str, physical_gpu_ids))}.",
            flush=True,
        )

    AppLauncher._resolve_device_settings = _resolve_device_settings_with_physical_gpu_map


DISTRIBUTED_PHYSICAL_GPU_IDS = _parse_physical_gpu_list_from_env()
_maybe_patch_app_launcher_for_physical_gpu_map(DISTRIBUTED_PHYSICAL_GPU_IDS)

if getattr(args_cli, "distributed", False) and DISTRIBUTED_PHYSICAL_GPU_IDS is None:
    cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible_devices:
        print(
            "[WARNING] Distributed training detected with CUDA_VISIBLE_DEVICES set. "
            "Isaac Sim / Omniverse may use physical GPU indices while PyTorch uses remapped CUDA ordinals. "
            "If you encounter hangs or GPU initialization errors, unset CUDA_VISIBLE_DEVICES and use "
            "ISAACLAB_PHYSICAL_GPUS instead.",
            flush=True,
        )

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
from datetime import datetime

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils.cli_args import update_rsl_rl_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def train():
    runner: OnPolicyRunner | AmpOnPolicyRunner

    rank_tag = f"rank={getattr(app_launcher, 'global_rank', 0)} local_rank={getattr(app_launcher, 'local_rank', 0)}"
    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
    env_class = task_registry.get_task_class(env_class_name)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    if args_cli.distributed:
        physical_gpu_id = _get_physical_gpu_id_for_local_rank(DISTRIBUTED_PHYSICAL_GPU_IDS)
        cuda_device_id = app_launcher.local_rank if physical_gpu_id is None else physical_gpu_id
        env_cfg.device = f"cuda:{cuda_device_id}"
        env_cfg.sim.device = f"cuda:{cuda_device_id}"
        agent_cfg.device = f"cuda:{cuda_device_id}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.scene.seed = seed
        agent_cfg.seed = seed

    print(f"[DEBUG][{rank_tag}] creating env on sim_device={env_cfg.sim.device} rl_device={agent_cfg.device}", flush=True)
    env = env_class(env_cfg, args_cli.headless)
    print(f"[DEBUG][{rank_tag}] env created", flush=True)

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    runner_class: OnPolicyRunner | AmpOnPolicyRunner = eval(agent_cfg.runner_class_name)
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    print(f"[DEBUG][{rank_tag}] runner created with log_dir={log_dir}", flush=True)

    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    print(f"[DEBUG][{rank_tag}] entering learn()", flush=True)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    train()
    simulation_app.close()
