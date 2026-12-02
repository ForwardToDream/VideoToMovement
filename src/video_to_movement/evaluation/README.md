# 定量评估模块 (`evaluation`)

统一评估轨迹连续性、物理限位合规性、PD 跟踪精度与平衡稳定性（[metrics.py](metrics.py)）：

- `compute_trajectory_metrics`：计算优化前后 Jerk、速度/加速度峰值、关节位置与速度超限率
- `compute_tracking_and_stability_metrics`：计算关节跟踪 RMSE、支撑期足部滑移、质心到支撑中心距离、力矩饱和率与仿真存活率
- `save_evaluation_report`：输出结构化 JSON 评测报告
