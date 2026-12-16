# 端到端编排 (`pipeline`)

正式流水线以 **1000 Hz MuJoCo + 50 Hz OpenLET SONIC 闭环物理可执行动作** 为终点。`simulation/` 输出 `physical_motion.npz/.pkl`、实机部署 49 列 50 Hz CSV `sonic_motion_50fps.csv`（含起止站姿过渡斜坡）、预览图 `sim_physics_rl_preview.jpg`，以及 `--render-video` 时的四宫格对比视频 `comparison.mp4`；开环 PD 仅做无渲染定量基线写入 `report.json`。

```bash
# 单视频或批量复用缓存（默认使用 config/robots/roban_s17/pipeline_roban_s17.yaml）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/target/dltv.mp4
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody/target/dltv/motion.npz
```

- 公开接口：`DEFAULT_PIPELINE_CONFIG`、`run_pipeline`、`run_pipeline_batch`。
- `--refresh-vision` 重跑视觉，`--no-vision-cache` 禁用缓存；缺失 SONIC 权重时显式报错（诊断可用 `--allow-kinematic-only`）。
- `physical_execution.status` 区分 `passed`、`degraded` 与 `failed_fall`（倒地不导出 `physical_motion` 与实机 CSV，仅保留 `rl_rollout_failed.npz`）；开启 `control.rl_tracker.sonic.ilc.enabled` 时自动执行单调验证的闭环 SONIC-ILC 精修，并在 `report.json` 记录 `performance` 实时倍率（`retargeting_rtf`、`policy_step_mean_ms`、`total_rtf`）。批量结果写入 `runs/<方案>/batch-<时间>.json`。
