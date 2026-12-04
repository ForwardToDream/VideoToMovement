# 视觉推理缓存 (`vision_motions`)

按视觉后端与视频路径分类保存可复用的 3D 人体姿态推理结果，避免重复运行耗时的视觉推理。

```text
data/vision_motions/
  <backend>/                   # 如 sam3dbody/、gvhmr/、mhr3d/
    <rel_video_path_no_ext>/   # 镜像 raw_videos/，如 short/pop-short/
      motion.npz               # 标准化 Z-up HumanMotionData
      motion_lafan1.bvh        # 原始 BVH（如有）
      preview_2d3d.jpg         # 预览图（如有）
      meta.json                # backend、source_video、source_sha256、fps、num_frames
    custom/<slug>-<sha8>/      # raw_videos 外的外部视频
```

## 常用命令

批量提取并缓存目录下所有视频（命中有效 SHA-256 缓存自动跳过，重跑加 `--force`）：

```bash
.venv/bin/python -m video_to_movement.vision --video data/raw_videos/short
```

直接批量使用已缓存的视觉结果跑下游重定向、轨迹优化与仿真评估：

```bash
MUJOCO_GL=egl .venv/bin/python -m video_to_movement.pipeline \
  --motion data/vision_motions/sam3dbody/short
```
