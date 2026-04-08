# Ultra Run 3.8m/s 域随机化与速度范围调整设计

## 目标

在不引入 symmetry augmentation / mirror loss 的前提下，先对 `ultra_run` 做最小可验证改动：

- 将前向速度命令上限提升到 `3.8 m/s`
- 为执行器补充收窄版域随机化
- 尽量保持其他训练因素不变，方便隔离变量观察效果

## 设计原则

1. **最小改动**：本轮不调整 reward 权重、不引入课程学习、不修改步态时钟。
2. **先保证可学**：执行器域随机化范围采用保守区间 `0.95 ~ 1.05x`，避免高速跑步尚未成型前就因随机化过强而发散。
3. **聚焦 ultra_run**：仅修改 `legged_lab/envs/ultra/run_cfg.py` 及必要的本地域随机化辅助函数。
4. **不覆盖其他任务**：`ultra_walk` 与 TienKung 相关任务本轮不动。

## 方案范围

### 速度命令

将 `ultra_run` 的 `lin_vel_x` 从 `(-0.6, 2.0)` 调整为 `(-0.6, 3.8)`，保持其他指令分量不变。

### 执行器域随机化

新增本地域随机化函数，对选定关节组在 `startup` 模式下执行缩放随机化：

- 腿部关节 `stiffness`: `0.95 ~ 1.05x`
- 腿部关节 `damping`: `0.95 ~ 1.05x`
- 脚踝关节 `stiffness`: `0.95 ~ 1.05x`
- 脚踝关节 `damping`: `0.95 ~ 1.05x`
- 腿部关节 `effort_limit_sim`: `0.95 ~ 1.05x`
- 脚踝关节 `effort_limit_sim`: `0.95 ~ 1.05x`

### 验证方式

由于当前环境缺少 IsaacLab 运行时，优先进行：

- Python 语法编译验证
- 配置值静态核对
- 代码 diff 自检

## 暂不纳入本轮

- symmetry augmentation / mirror loss
- reward 权重强化
- 课程学习
- 观测延迟、传感器 bias 等额外随机化
