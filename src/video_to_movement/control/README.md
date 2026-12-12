# 稳定控制与 RL 物理跟踪 (`control`)

提供关节空间 PD 内环、通用 ONNX RL 全身跟踪控制器，以及正式的 SuperMimic GenCoord GPU 训练、显式 PD 稳定性校验、ONNX 导出与留出评估入口。

## 公开接口

- `load_control_config(control_yaml, robot_yaml)`：读取仿真、PD（含显式欧拉安全阻尼）、安全限幅与 `rl_tracker` 配置（`ControlConfig` / `RLTrackerConfig`）。
- `JointPDController.from_config(config)`：XML 顺序状态/目标 → 执行器顺序力矩与饱和掩码。
- `RLMotionTrackingController.from_checkpoint(onnx_path, config)`：零 PyTorch 依赖（`onnxruntime`）加载 `policy.onnx` 与 `policy_meta.json`，`reset(traj)` 绑定任意参考轨迹，`compute_torques_from_state(...)` 以 50 Hz 更新目标并驱动 500 Hz PD 内环；`last_action` 返回最近动作。
- `check_explicit_pd_stability(ctrl_cfg, robot_cfg)`：基于 MJCF 质量矩阵校验全关节显式阻尼比 $k_d\Delta t/M_{jj}\le 1.0$，防止低惯量关节在 GPU→CPU 迁移时出现 250 Hz 锯齿振荡。
- `train_supermimic_policy` / `evaluate_supermimic_policy_gpu` / `install_rl_checkpoint`：清洁足底胶囊 MJCF 构建、世界模型 RL 训练（默认 8,001 轮与平滑帕累托奖励）、全配置落盘 `input.json` 与通用 ONNX 导出。

## 命令行（GPU 训练与评估）

```bash
export PYTHONPATH=src TORCH_COMPILE_DISABLE=1 XDG_CACHE_HOME="$PWD/runtime/sm-cache"
py=runtime/tracking-gpu/bin/python
batch=$(ls -t runs/roban_s17_inplace_dance/batch-*.json | head -1)
"$py" -m video_to_movement.control train "$batch" --out runs/supermimic/s17-latest --install
"$py" -m video_to_movement.control eval-gpu runs/supermimic/s17-latest
```

原生 CPU MuJoCo 四维评估与跨版本 JSON/CSV 台账见 [pipeline](../pipeline/README.md) 的 `video_to_movement.pipeline.rl_eval`。
