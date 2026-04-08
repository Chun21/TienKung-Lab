# TienKung-Lab: Ultra Robot Locomotion

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![RSL_RK](https://img.shields.io/badge/RSL_RL-2.3.1-silver)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)

RL-based locomotion control for the Ultra humanoid robot, integrating AMP-style rewards with periodic gait rewards. Built on IsaacLab with Sim2Sim transfer to MuJoCo.

## Installation

Requires IsaacSim 4.5.0 and IsaacLab 2.1.0.

1. Install Isaac Lab: [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) (conda recommended).

2. Clone and install:

```bash
cd TienKung-Lab
pip install -e .
cd rsl_rl && pip install -e .
```

3. Verify:

```bash
python legged_lab/scripts/train.py --task=ultra_walk --headless --num_envs=64
```

## Tasks

| Task | Description | Task Name |
| :--: | :---------: | :-------: |
| Walk | Stable walking gait | `ultra_walk` |
| Run | Running gait | `ultra_run` |

## Motion Data

Motion data is stored under `legged_lab/envs/ultra/datasets/`, split into two directories:

### `motion_visualization/`

Used for motion playback to check motion quality. Data fields: `[root_pos, root_rot, dof_pos, root_lin_vel, root_ang_vel, dof_vel]`

| File | Motion |
| :--- | :----- |
| `walk007.txt` | Walking |
| `jogging.txt` | Jogging |
| `run.txt` | Running |

### `motion_amp_expert/`

Used during training as expert reference data for AMP discriminator. Data fields: `[dof_pos, dof_vel, end-effector_pos]`

| File | Motion |
| :--- | :----- |
| `walk007.txt` | Walking |
| `jogging.txt` | Jogging |
| `run.txt` | Running |

## Usage

### Visualize Motion

```bash
python legged_lab/scripts/play_amp_animation.py --task=ultra_walk --num_envs=1
python legged_lab/scripts/play_amp_animation.py --task=ultra_run --num_envs=1
```

### Train

```bash
python legged_lab/scripts/train.py --task=ultra_walk --headless --num_envs=4096
python legged_lab/scripts/train.py --task=ultra_run --headless --num_envs=4096
```

### Play

```bash
python legged_lab/scripts/play.py --task=ultra_walk --num_envs=1
python legged_lab/scripts/play.py --task=ultra_run --num_envs=1
```

### Sim2Sim (MuJoCo)

Trained policy is exported automatically during play and saved to `logs/ultra_run/[timestamp]/exported/policy.pt`.

```bash
python legged_lab/scripts/sim2sim_ultra.py --task=walk --policy path/to/policy.pt --duration 100
python legged_lab/scripts/sim2sim_ultra.py --task=run --policy path/to/policy.pt --duration 100
```

## Troubleshooting

### Pylance Missing Indexing

Add extension paths in `.vscode/settings.json`:

```json
{
    "python.analysis.extraPaths": [
        "${workspaceFolder}/legged_lab",
        "<path-to-IsaacLab>/source/isaaclab_tasks",
        "<path-to-IsaacLab>/source/extensions",
        "<path-to-IsaacLab>/source/isaaclab_assets",
        "<path-to-IsaacLab>/source/isaaclab_rl",
        "<path-to-IsaacLab>/source/isaaclab"
    ]
}
```

## Acknowledgement

* [Legged Lab](https://github.com/Hellod035/LeggedLab)
* [RSL RL](https://github.com/leggedrobotics/rsl_rl)
* [AMP_for_hardware](https://github.com/Alescontrela/AMP_for_hardware)
* [Humanoid-Gym](https://github.com/roboterax/humanoid-gym)
