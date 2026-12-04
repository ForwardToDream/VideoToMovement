# 重定向算法探索

基线为 `8826889`，输入为 8 段 SAM3DBody-cpp 缓存动作。对照 B-spline、去噪、双向 IK、时间偏移和末端校正，共 65 组参数、520 条候选轨迹。

## 候选

统一 B-spline 平滑后，联合校正整段轨迹中双侧手腕位置与前臂方向，并惩罚关节修正的二阶差分。每条候选使用同一约束审计。关节急动或高频能量超过基线时，缩小修正幅度。

参数为样条截止频率 3.0 Hz、时间正则尺度 0.19 s、单次关节修正上限 0.24 rad、前臂残差权重 1.4。手腕误差从 0.296 降至 0.237 臂长，前臂方向误差从 6.38° 降至 4.56°，关节急动 RMS 从 356 降至 301 rad/s³。这三项在 8 段均改善，脚部俯仰误差从 2.75° 增至 2.81°。结果来自现有缓存动作。

## 本地复跑

从仓库根目录运行本地实验脚本。已有 `runs/generalized-retargeting/` 基线时可复用。

```bash
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody/short --experiment generalized-retargeting
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/retargeting_search/sweep.py \
  --output runs/retargeting-search/replay --jobs 4
.venv/bin/python experiments/retargeting_search/compare.py runs/retargeting-search/replay
```

本轮汇总位于 `runs/retargeting-search/2026-12-04-summary.json`。姿态与流畅性分别统计，各段等权。加 `--save-candidates` 可保存轨迹。
