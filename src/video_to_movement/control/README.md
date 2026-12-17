# 稳定控制与 SONIC 物理跟踪 (`control`)

提供配置驱动的关节空间 PD 控制器与 OpenLET SONIC 5 输入 ONNX 全身闭环物理跟踪器，以及实机部署 49 列 50 Hz CSV 导出工具。所有关节顺序、方向符号、默认站姿、PD 增益、IMU/躯干帧与过渡斜坡参数均由 `config/robots/*/*.yaml` 提供。

## 公开接口

- `load_control_config(control_yaml, robot_yaml)`：读取仿真步长、PD 增益、安全限幅、`SonicTrackerConfig` 与跌倒/质量阈值。
- `JointPDController.from_config(config)`：XML 顺序状态/目标 → 执行器顺序力矩与饱和掩码。
- `SonicMotionTrackingController.from_checkpoint(onnx_path, config)`：通过 `onnxruntime` 加载 OpenLET SONIC 5 输入 ONNX（`prop`/`boot`/`tracking_error`/`target`/`rbt_cmd_mf`），50 Hz 推理并驱动 1000 Hz PD 内环；通过 MuJoCo FK 精确读取 IMU 姿态与本地角速度。
- `build_sonic_motion_clip(traj, config, add_standing_ramps=...)` / `add_standing_ramps_to_clip` / `save_sonic_csv` / `load_sonic_csv`：将 XML 顺序轨迹转换为策略空间 `SonicMotionClip`（可选起止站姿平滑过渡斜坡），并读写实机部署 49 列 50 Hz CSV。
- `refine_sonic_clip_ilc(...)`（[sonic_ilc.py](sonic_ilc.py)）：基于依赖倒置的接触感知物理顺应闭环 ILC，上肢前馈追姿态、下肢与骨盆 XY 向真实物理支撑解平滑顺应，以零倒地 + 接触颤振 + 足底滑移 + 关节 RMSE 严格单调下降为验收门控。
