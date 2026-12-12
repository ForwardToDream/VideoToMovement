# 实验

- [Roban S17 原地舞蹈](roban_s17_inplace_dance/pipeline.yaml)是正式流水线基线。
- [重定向算法探索](retargeting_search/README.md)比较姿态保真度、流畅性与轨迹约束。
- [物理跟踪实验与对照](motion_tracking/README.md)保存 SuperMimic 升级记录与 CPU PPO/TD3 对照基准（正式 RL 训练与推理已升入 [control](../src/video_to_movement/control/README.md)）。
- 本地历史实验位于 `motion_diagnosis/`、`motion_window_probe/` 和 `retarget_fidelity_validation/`。

实验目录保存方案、脚本和简要结论。完整运行产物归档到 `runs/<实验名>/`，运行依赖和构建缓存放在 `runtime/`。复用 [SAM3DBody-cpp 缓存](../data/vision_motions/README.md)和[评估指标](../src/video_to_movement/evaluation/README.md)。
