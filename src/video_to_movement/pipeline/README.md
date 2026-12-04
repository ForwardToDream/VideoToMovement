# 端到端编排 (`pipeline`)

```bash
# 单视频（自动命中/回写 data/vision_motions 缓存）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/short/pop-short.mp4

# 批量直接复用已缓存的视觉推理结果（支持单个 motion.npz、目录或 --vision-backend 过滤）
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody/short
```

默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)。[SAM3DBody-cpp](../vision/README.md)是视频姿态推理入口；`--refresh-vision` 强制重跑视觉，`--no-vision-cache` 禁用缓存。批量运行汇总写入 `runs/<方案>/batch-<时间>.json`。

每次运行写入 `runs/<方案>/<运行 ID>/`。用 `--experiment` 指定归档组，`--runs-dir` 指定归档根目录。

- `run.json` 记录输入 SHA-256、Git 版本、开始与结束时间和状态。执行出错时保留错误与已完成的产物。
- `config/` 保存本次传给各阶段的配置副本。
- 阶段产物分别位于 `vision/`、`retargeting/`、`trajectory_opt/` 和 `simulation/`。运行完成后生成 `report.json`，记录相对产物路径、[轨迹可行性](../trajectory_opt/README.md)和仿真倒地结果。
