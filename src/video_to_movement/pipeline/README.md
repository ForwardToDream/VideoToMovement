# 端到端编排 (`pipeline`)

正式流水线默认以 **500 Hz MuJoCo 闭环 RL 物理世界可执行动作**为终点。`simulation/` 输出 `physical_motion.npz/.pkl`、单张预览图 `sim_physics_rl_preview.jpg`，以及 `--render-video` 时的唯一 2×2 四宫格对比视频 `comparison.mp4`（原视频 | 视觉 3D 骨架 / 运动学参考 | RL 物理执行）；开环 PD 仅做无渲染定量基线写入 `report.json`。

```bash
# 单视频或批量复用缓存（默认加载 control.rl_tracker.policy_checkpoint）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/aistpp/pop.mp4 --render-video
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody

# RL 策略原生 CPU MuJoCo 四维评估 + 自动刷新 JSON/CSV 实验台账
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline.rl_eval eval \
  runs/supermimic/s17-latest --full-clips
.venv/bin/python -m video_to_movement.pipeline.rl_eval ledger runs/supermimic
```

- 公开接口：`run_pipeline`、`run_pipeline_batch`、`evaluate_rl_run_cpu`、`collect_rl_runs_ledger`。
- 默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)。`--refresh-vision` 重跑视觉，`--no-vision-cache` 禁用缓存；缺失默认 RL 权重时显式报错（诊断可用 `--allow-kinematic-only`）。
- `physical_execution.status` 区分 `passed`（零倒地且动作质量达标）、`degraded`（零倒地但流畅/相似度超标）与 `failed_fall`（倒地事故）；批量结果写入 `runs/<方案>/batch-<时间>.json`。
