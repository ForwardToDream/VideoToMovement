# 端到端编排 (`pipeline`)

按单向依赖 `pipeline → 阶段模块 → common` 串联视觉提取、Roban S17 运动重定向、自适应 B-spline 优化、PD 控制与 MuJoCo 运动学/动力学仿真及定量评估。

```bash
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/short/pop-short.mp4
```

默认使用[基线实验](../../../experiments/roban_s17_inplace_dance/pipeline.yaml)和 SAM3DBody。[后端准备](../vision/README.md)包含运行环境说明。加 `--vision-backend rtmw3d` 可显式切换后端，用 `--config` 指定实验配置。

每次运行写入 `runs/<方案>/<运行 ID>/`。用 `--experiment` 指定归档组，`--runs-dir` 指定归档根目录。

- `run.json` 记录输入 SHA-256、Git 版本、开始与结束时间和状态。执行出错时保留错误与已完成的产物。
- `config/` 保存本次传给各阶段的配置副本。
- 阶段产物分别位于 `vision/`、`retargeting/`、`trajectory_opt/` 和 `simulation/`。成功后生成 `report.json`，产物路径相对于本次运行目录。仿真是否倒地记录在报告的物理评测中。
