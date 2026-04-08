# Ultra Run 3.8m/s 域随机化 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 在 `ultra_run` 中将前向速度命令上限提升至 3.8 m/s，并增加收窄版执行器域随机化。

**Architecture:** 通过在 `legged_lab/mdp` 增加本地域随机化辅助函数，为 `run_cfg.py` 中的 `startup` 事件补充执行器刚度、阻尼和力矩上限随机化；同时仅修改 `ultra_run` 的 `lin_vel_x` 指令范围，保持其他训练结构不变。

**Tech Stack:** Python, IsaacLab 配置类, RSL-RL 训练配置

---

### Task 1: 新增本地域随机化函数

**Files:**
- Create: `legged_lab/mdp/domain_randomization.py`
- Modify: `legged_lab/mdp/__init__.py`

**Step 1: 写最小静态验证思路**

确认新增函数只依赖 `torch`、`SceneEntityCfg`、`Articulation` 类型提示，不引入额外运行时依赖。

**Step 2: 实现最小函数**

实现一个可按 joint group 对 `joint_effort_limits` 进行缩放随机化的函数，支持 `uniform` + `scale`。

**Step 3: 导出函数**

在 `legged_lab/mdp/__init__.py` 中导出该函数，保证 `run_cfg.py` 可通过 `mdp.xxx` 引用。

**Step 4: 编译验证**

Run: `python -m py_compile legged_lab/mdp/domain_randomization.py legged_lab/mdp/__init__.py`
Expected: 命令退出码为 0。

### Task 2: 修改 ultra_run 配置

**Files:**
- Modify: `legged_lab/envs/ultra/run_cfg.py`

**Step 1: 调整前向速度范围**

将 `lin_vel_x` 上限从 `2.0` 调整为 `3.8`。

**Step 2: 增加执行器随机化事件**

增加腿部和脚踝的 actuator gain 随机化事件，以及对应的 effort limit 随机化事件，全部采用 `0.95 ~ 1.05x`。

**Step 3: 静态检查配置引用**

确认新增事件使用的函数名、joint group 和参数名拼写正确。

**Step 4: 编译验证**

Run: `python -m py_compile legged_lab/envs/ultra/run_cfg.py`
Expected: 命令退出码为 0。

### Task 3: 统一验证与人工复核

**Files:**
- Modify: `docs/plans/2026-04-08-ultra-run-3p8-domain-rand-design.md`
- Modify: `docs/plans/2026-04-08-ultra-run-3p8-domain-rand.md`

**Step 1: 全量编译验证**

Run: `python -m py_compile legged_lab/envs/ultra/run_cfg.py legged_lab/mdp/__init__.py legged_lab/mdp/domain_randomization.py`
Expected: 命令退出码为 0。

**Step 2: 检查 diff**

Run: `git diff -- legged_lab/envs/ultra/run_cfg.py legged_lab/mdp/__init__.py legged_lab/mdp/domain_randomization.py docs/plans/2026-04-08-ultra-run-3p8-domain-rand-design.md docs/plans/2026-04-08-ultra-run-3p8-domain-rand.md`
Expected: 仅包含本轮目标相关改动。

**Step 3: 输出后续观察项**

记录训练时需要重点观察的指标：`Train/mean_episode_length`、`Episode_Reward/track_lin_vel_x_exp`、跌倒率、4 m/s 附近速度跟踪误差。
