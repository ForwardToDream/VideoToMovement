# 端到端编排 (`pipeline`)

```bash
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/short/pop-short.mp4
```

默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)。[SAM3DBody-cpp](../vision/README.md)是视频姿态推理入口。用 `--config` 指定实验配置。

每次运行写入 `runs/<方案>/<运行 ID>/`。用 `--experiment` 指定归档组，`--runs-dir` 指定归档根目录。

- `run.json` 记录输入 SHA-256、Git 版本、开始与结束时间和状态。执行出错时保留错误与已完成的产物。
- `config/` 保存本次传给各阶段的配置副本。
- 阶段产物分别位于 `vision/`、`retargeting/`、`trajectory_opt/` 和 `simulation/`。运行完成后生成 `report.json`，记录相对产物路径、[轨迹可行性](../trajectory_opt/README.md)和仿真倒地结果。
