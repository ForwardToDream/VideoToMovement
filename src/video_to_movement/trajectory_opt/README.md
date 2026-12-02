# 轨迹优化模块 (`trajectory_opt`)

对重定向得到的 `RobotTrajectoryData` 执行重采样（30 → 50 Hz）、节奏关键帧检测与自适应 5 阶 B-spline 最小加加速度平滑（同时提供 `quintic_poly` 与 `savgol` 消融分支），并强制施加关节位置、速度与原地根节点范围约束。

## 核心接口

- [optimizer.py](optimizer.py)：`optimize_robot_trajectory`、`detect_dance_keyframes`、`resample_trajectory`
- [runner.py](runner.py)：`optimize_trajectory` 与 CLI 入口

## 运行方式

```bash
.venv/bin/python -m video_to_movement.trajectory_opt \
  --input runs/manual/pop-short/retargeting/retargeted.pkl \
  --output-dir runs/manual/pop-short/trajectory_opt
```

输出 `optimized.pkl`，含 `dof_vel`、`dof_acc` 与优化前后 Jerk 统计。
