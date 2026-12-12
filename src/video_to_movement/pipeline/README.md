# 端到端编排 (`pipeline`)

正式流水线默认以 **500 Hz MuJoCo 闭环 RL 物理世界可执行动作**为终点。`simulation/` 目录精简为：`physical_motion.npz/.pkl`、单张预览图 `sim_physics_rl_preview.jpg`，以及开启 `--render-video` 时的唯一 2×2 四宫格对比视频 `comparison.mp4`（原视频 | 视觉 3D 骨架 / 运动学参考 | RL 物理执行）；开环 PD 仅做无渲染定量基线写入 `report.json`。

```bash
# 单视频（自动命中/回写 data/vision_motions 缓存，默认加载 control.rl_tracker.policy_checkpoint）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/aistpp/pop.mp4 --render-video

# 批量复用缓存视觉结果（可用 --rl-policy 指定自定义 ONNX 策略）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody
```

- 默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)。`--refresh-vision` 重跑视觉，`--no-vision-cache` 禁用缓存。
- 若缺少默认 RL 权重（`data/checkpoints/rl_tracker_roban_s17.onnx`），流水线显式报错并提示通过 [control](../control/README.md) 训练安装；仅在诊断或首次生成运动学训练集时用 `--allow-kinematic-only` 跳过 RL。
- 每次运行归档至 `runs/<方案>/<运行 ID>/`（含 `run.json`、`config/`、阶段产物与 `report.json`），`physical_execution.status` 区分 `passed`（零倒地且相似度/流畅度/自然度全达标）、`degraded`（零倒地但动作质量超标）与 `failed_fall`（倒地事故）；批量汇总写入 `runs/<方案>/batch-<时间>.json`。
