# 稳定控制与 RL 物理跟踪 (`control`)

提供关节空间 PD 内环、通用 ONNX RL 全身跟踪控制器，以及正式的 SuperMimic GenCoord GPU 训练、ONNX 导出与留出评估入口。

## 公开接口

- `load_control_config(control_yaml, robot_yaml)`：读取仿真、PD、安全限幅与 `rl_tracker` 配置（`ControlConfig` / `RLTrackerConfig`）。
- `JointPDController.from_config(config)`：XML 顺序状态/目标 → 执行器顺序力矩与饱和掩码。
- `RLMotionTrackingController.from_checkpoint(onnx_path, config)`：零 PyTorch 依赖（`onnxruntime`）加载 `policy.onnx` 与 `policy_meta.json`，`reset(traj)` 绑定任意参考轨迹，`compute_torques_from_state(...)` 以 50 Hz 更新目标并驱动 500 Hz PD 内环。
- `train_supermimic_policy` / `evaluate_supermimic_policy_gpu` / `install_rl_checkpoint`：基于配置驱动的清洁足底胶囊 MJCF 构建、世界模型 RL 训练与通用 ONNX 导出。

## 命令行（GPU 训练与安装）

```bash
export PYTHONPATH=src TORCH_COMPILE_DISABLE=1 XDG_CACHE_HOME="$PWD/runtime/sm-cache"
py=runtime/tracking-gpu/bin/python
batch=$(ls -t runs/roban_s17_inplace_dance/batch-*.json | head -1)
"$py" -m video_to_movement.control train "$batch" --out runs/supermimic/s17-latest --iterations 4001 --install
"$py" -m video_to_movement.control eval-gpu runs/supermimic/s17-latest
```
