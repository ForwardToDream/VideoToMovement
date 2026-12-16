# 轨迹审计模块 (`trajectory_opt`)

对 U2 重定向输出的 `RobotTrajectoryData` 执行无损重采样（若输入非目标帧率）、速度/加速度与 MuJoCo FK 质心计算，以及非破坏性硬物理可行性审计（保留 U2 耦合求解的 CoM、足底高度与 C2 平滑解）。

## 核心接口

- [optimizer.py](optimizer.py)：`optimize_robot_trajectory`、`resample_trajectory`
- [constraints.py](constraints.py)：`audit_physical_constraints`、`summarize_physical_feasibility`（关节位置/速度/加速度限位、最小膝角、MuJoCo 自碰撞、地面穿透与支撑悬空、无接触上肢逆动力学力矩估计）
- [config.py](config.py)：`RobotLimits`、`TrajectoryOptConfig`、`load_robot_limits`、`load_trajectory_opt_config`
- [runner.py](runner.py)：`optimize_trajectory` 与 CLI 入口

## 运行方式

```bash
.venv/bin/python -m video_to_movement.trajectory_opt \
  --input runs/manual/dltv/retargeting/retargeted.pkl \
  --output-dir runs/manual/dltv/trajectory_opt
```

输出 `optimized.pkl`，含 `dof_vel`、`dof_acc`、`com_pos` 与 `physical_constraints` / `physical_feasibility` 审计结果。
