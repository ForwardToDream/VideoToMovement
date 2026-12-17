# 数据

- [raw_videos/](raw_videos/README.md) 保存 AIST++ 和哔哩哔哩原视频及统一清单。
- [vision_motions/](vision_motions/README.md) 按视觉方案缓存可复用的视频 3D 视觉推理结果，供单条与批量流水线直接复用。
- `checkpoints/` 保存可复用模型权重。模型准备见[视觉模块](../src/video_to_movement/vision/README.md)。
- 脏数据/半身遮挡压测集生成脚本见 [scripts/data/](../scripts/data/README.md)。

派生轨迹、预览和报告随[运行归档](../src/video_to_movement/pipeline/README.md)保存。
