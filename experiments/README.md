# 实验与指标

[Roban S17 原地舞蹈](roban_s17_inplace_dance/pipeline.yaml) 定义基线配置。新增方案可在独立子目录中维护阶段配置引用、输入清单和评测定义。

| 目标 | 指标 |
| --- | --- |
| 相似度 | MPJPE、PA-MPJPE、关节方向与末端位置误差 |
| 流畅性 | Mean Squared Jerk、速度谱平滑度、加速度峰值 |
| 稳定性 | CoM-ZMP 裕度、足底滑动量、跌倒率、关节与力矩越界率 |
| 表现力 | 节拍对齐误差、动作幅度保持率、关键帧到位度 |

在 SAM3DBody-cpp 产出的人体动作上，使用 [AIST 视频](../data/raw_videos/README.md) 对重定向、轨迹优化和控制器做消融。

运行结果保存在 `runs/<方案>/<运行 ID>/`。执行方式见[流水线说明](../src/video_to_movement/pipeline/README.md)。
