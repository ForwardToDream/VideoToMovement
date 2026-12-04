# 轨迹优化模块 (`trajectory_opt`)

对重定向得到的 `RobotTrajectoryData` 执行重采样（30 → 50 Hz）、节奏关键帧检测与自适应 5 阶 B-spline 最小加加速度平滑（同时提供 `quintic_poly` 与 `savgol` 消融分支），并汇总轨迹级硬物理约束与 MuJoCo 可行性审计。

## 核心接口

- [optimizer.py](optimizer.py)：`optimize_robot_trajectory`、`detect_dance_keyframes`、`resample_trajectory`
- [constraints.py](constraints.py)：`enforce_physical_constraints`、`project_kinematic_limits`、`resolve_self_collisions`、`audit_physical_constraints`（位置/速度/加速度硬限位、接触雅可比自碰撞推离、最小膝角、上肢力矩兜底、保留腾空净空的宽松平滑 FK 贴地与零穿地）
- [runner.py](runner.py)：`optimize_trajectory` 与 CLI 入口

## 运行方式

```bash
.venv/bin/python -m video_to_movement.trajectory_opt \
  --input runs/manual/pop-short/retargeting/retargeted.pkl \
  --output-dir runs/manual/pop-short/trajectory_opt
```

输出 `optimized.pkl`，含 `dof_vel`、`dof_acc` 与优化前后 Jerk 统计。

`physical_feasibility` 记录离线轨迹检查结论（`passed`、`failed` 或 `incomplete`）及问题项。上肢力矩为无接触估计。
