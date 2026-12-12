# 端到端编排 (`pipeline`)

```bash
# 单视频（自动命中/回写 data/vision_motions 缓存）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/aistpp/pop.mp4

# 复用缓存视觉结果并接入通用 ONNX RL 物理跟踪策略
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody \
  --rl-policy data/checkpoints/rl_tracker_roban_s17.onnx
```

默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)。`--refresh-vision` 重跑视觉，`--no-vision-cache` 禁用缓存；若 `--rl-policy` 或 `control.rl_tracker.policy_checkpoint` 指向有效 ONNX 策略（可用 `--no-rl-policy` 关闭），自动追加 50 Hz 闭环 RL 物理仿真，导出 `simulation/rl_executed.npz`、`sim_physics_rl*` 与 `physics_rl_sim_metrics`。

每次运行写入 `runs/<方案>/<运行 ID>/`，批量汇总写入 `runs/<方案>/batch-<时间>.json`：

- `run.json` 记录输入 SHA-256、Git 版本、起止时间与状态。
- `config/` 保存各阶段配置快照。
- 阶段产物位于 `vision/`、`retargeting/`、`trajectory_opt/` 与 `simulation/`，`report.json` 汇总相对产物路径、物理可行性及 PD/RL 仿真指标。
