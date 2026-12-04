# 重定向模块 (`retargeting`)

基于 MuJoCo + Mink 微分逆运动学（QP 求解），将标准化 `HumanMotionData` 映射为 Roban S17 的 21 自由度 `RobotTrajectoryData`（内置 `CollisionAvoidanceLimit` 自碰撞规避、关节位置/速度限位、`min_knee_angle_rad` 膝角保护、尺度归一化与保留腾空弧段的逐帧 FK 贴地对齐）。

双臂以躯干为参考跟踪方向与手腕位置，双脚跟踪俯仰变化。完整流水线可在轨迹优化阶段统一限制手臂速度，此时原始 IK 输出是姿态参考。

## 核心接口

- [mink_retargeter.py](mink_retargeter.py)：`MinkHumanRetargeter`（全身 QP IK 与自碰撞/防锁死约束）
- [io.py](io.py)：`RobotTrajectoryData` `.pkl` / `.npz` 存取（基座四元数为 `xyzw`，关节为 XML 顺序）及 `leju-gmr` 兼容 CSV 导出
- [runner.py](runner.py)：`retarget_human_motion` 与 CLI 入口

## 运行方式

在运行环境中安装 `python -m pip install -e '.[retargeting]'`，并按[资源下载说明](../../../scripts/setup/README.md)准备机器人模型。

```bash
.venv/bin/python -m video_to_movement.retargeting \
  --input runs/manual/pop-short/vision/motion.npz \
  --output-dir runs/manual/pop-short/retargeting
```

输出 `retargeted.pkl` 与 `retargeted.csv`。

[Leju-GMR 源码与接口分析](leju_gmr_analysis.md)
