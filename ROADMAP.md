# 实施计划

1. 准备环境并验证 Leju-GMR 基准数据。
2. 打通 RGB 视频 → SAM3DBody-cpp → 运动重定向 → MuJoCo 回放。
3. 加入 B-spline、自适应平滑与关键帧保持。
4. [物理跟踪实验](experiments/motion_tracking/README.md)对比低算力策略，验证平衡、动作还原与跨视频泛化。
5. 验证完整起停、参数扰动和跨仿真器迁移，再准备 ROS 2 真机部署。

候选方案包括重定向的 Leju-GMR、PyRoki，以及动力学的 Pinocchio、Crocoddyl。
