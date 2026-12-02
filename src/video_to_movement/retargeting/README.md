# 重定向模块 (`retargeting`)

基于 MuJoCo + Mink 微分逆运动学（QP 求解），将标准化 `HumanMotionData` 映射为 Roban S17 的 21 自由度 `RobotTrajectoryData`（保留关节限位、速度限位、尺度归一化与足部接触状态）。

## 核心接口

- [mink_retargeter.py](mink_retargeter.py)：`MinkHumanRetargeter`（按腿长/躯干比例自适应缩放并求解全身 QP IK）
- [io.py](io.py)：`RobotTrajectoryData` `.pkl` / `.npz` 存取（基座四元数为 `xyzw`，关节为 XML 顺序）及 `leju-gmr` 兼容 CSV 导出
- [runner.py](runner.py)：`retarget_human_motion` 与 CLI 入口

## 运行方式

```bash
.venv/bin/python -m video_to_movement.retargeting \
  --input runs/manual/pop-short/vision/motion.npz \
  --output-dir runs/manual/pop-short/retargeting
```

输出 `retargeted.pkl` 与 `retargeted.csv`。

[Leju-GMR 源码与接口分析](leju_gmr_analysis.md)
