# 定量评估模块 (`evaluation`)

统一评估轨迹连续性、物理限位合规性、PD 跟踪精度与平衡稳定性（[metrics.py](metrics.py)）：

- `compute_vision_metrics`：计算人体 3D 骨架 RMS Jerk、骨盆 `>2 Hz` 分轴抖动及 `>4 Hz` 加速度高频能量占比
- `compute_trajectory_metrics`：计算优化前后 Jerk、速度/加速度峰值、`>6 Hz` 高频能量占比与关节限位超限率
- `compute_tracking_and_stability_metrics`：计算关节跟踪 RMSE、支撑期足部滑移、落步窗 P95 滑移、最差 0.5 s 滑移与 Top-3 异常时间戳、短时接触颤振率（`<=200 ms`）、质心到支撑中心距离、力矩饱和率与仿真存活率
- `compute_rl_execution_metrics`：汇总存活区间追踪、全片/落步窗腿部 Jerk、高频加速度占比、动作平滑度与限位超限率
- `save_evaluation_report`：输出结构化 JSON 评测报告
- `evaluate_execution_quality_gates` / `audit_batch_quality` / `format_batch_quality_audit`（[gates.py](gates.py)）：单视频全指标门禁与多视频一票否决（All-Clips × All-Metrics）汇总审计，显式输出每条违规视频与最差指标

物理支撑指标优先使用同步的仿真触地标签。RL 执行按存活区间记录自碰撞最大穿透深度 `worst_self_collision_mm`。

RL 关节限位按物理步统计，位置与速度含初始状态，加速度取相邻物理步速度差除以 `sim_dt`。平滑度仍按输出帧率计算。

`compute_motion_fidelity` 在相同时间戳、骨盆朝向对齐坐标系下比较人体骨架与机器人轨迹，报告双侧腕向量、前臂/大小腿方向、屈膝角、脚部俯仰、逐脚净空、躯干直立与腿长归一化水平位移（`human_xy_rmse_m`、`root_xy_range_ratio`、`root_xy_vel_corr`）。
