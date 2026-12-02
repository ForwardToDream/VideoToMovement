# 端到端编排 (`pipeline`)

按单向依赖 `pipeline → 阶段模块 → common` 串联视觉提取、Roban S17 运动重定向、自适应 B-spline 优化、PD 控制与 MuJoCo 运动学/动力学仿真及定量评估。

```bash
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --video data/raw_videos/short/pop_gPO_sBM_c01_d10_mPO0_ch01.mp4 \
  --config config/robots/roban_s17/pipeline_roban_s17_inplace.yaml
```

产物保存在 `data/{human_motion,retargeted_motion,optimized_motion}/<seq>/` 与 `experiments/logs/<seq>/report.json`。
