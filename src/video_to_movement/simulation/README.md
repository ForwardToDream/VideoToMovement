# 仿真验证模块 (`simulation`)

基于 MuJoCo（`MUJOCO_GL=egl` 离屏渲染）提供两类仿真验证入口：

- `run_kinematic_playback`：运动学逐帧回放，提取真实质心 `subtree_com`、双脚位置并输出 6 帧诊断拼图 `sim_kinematic_preview.jpg`
- `run_physics_rollout`：500 Hz 动力学仿真与 50 Hz 关节驱动循环，记录倒地时刻、力矩饱和率与轨迹跟踪状态，并输出 `sim_physics_preview.jpg`
