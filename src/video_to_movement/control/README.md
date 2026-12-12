# 稳定控制模块 (`control`)

提供关节空间 PD 控制、硬件安全限幅与通用 ONNX 强化学习全身跟踪控制器（兼容 SuperMimic GenCoord 导出契约）。

- `load_control_config(control_yaml, robot_yaml)`：读取仿真、PD、安全限幅与 `rl_tracker` 配置。
- `JointPDController.from_config(config)`：接收 XML 顺序关节状态与目标，输出执行器顺序力矩及饱和掩码。
- `RLMotionTrackingController.from_checkpoint(onnx_path, config)`：通过 `onnxruntime` 加载通用策略 `policy.onnx` 与 `policy_meta.json`，调用 `reset(traj)` 绑定任意参考轨迹后，通过 `compute_torques_from_state(qpos, qvel, frame_idx, update_policy)` 以 50 Hz 更新目标并驱动 500 Hz PD 内环。
