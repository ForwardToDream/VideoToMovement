# 实施计划

1. 准备环境并验证 Leju-GMR 基准数据。
2. 打通 RGB 视频 → SAM3DBody-cpp → 运动重定向 → 轨迹优化（B-spline、自适应平滑与硬物理约束）。
3. 将 SuperMimic 世界模型 RL 物理跟踪升级为正式[控制阶段](src/video_to_movement/control/README.md)与[流水线](src/video_to_movement/pipeline/README.md)强制终点，导出通用 ONNX 策略并在原生 500 Hz MuJoCo 中输出物理可行动作。
4. 深化 RL 精细姿态还原（长训、容量与上肢奖励）、验证完整起停、参数扰动与跨仿真器迁移，再准备 ROS 2 真机部署。
