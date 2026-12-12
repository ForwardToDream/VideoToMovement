# 仿真验证与视频渲染模块 (`simulation`)

基于 MuJoCo 提供离屏渲染与交互式 3D 回放能力：

- `run_kinematic_playback`：运动学逐帧回放，提取真实质心 `subtree_com` 与双脚位置，输出 6 帧诊断拼图 `sim_kinematic_preview.jpg` 与可选 H.264 视频 `sim_kinematic.mp4`。
- `run_physics_rollout`：以 `sim_dt` 推进物理，支持 `compute_ctrl_fn`（PD 基线）或 `state_ctrl_fn` + `policy_dt`（50 Hz 闭环 RL 策略 + 500 Hz 内环），按 `artifact_prefix` 输出预览图与视频，并记录倒地、力矩饱和率与实际执行轨迹。
- `render_three_panel_comparison` / `render_side_by_side_comparison`：将原始真人视频、3D 人体骨架与 MuJoCo 机器人视频按时间轴同步拼接导出 H.264 MP4。
- `launch_interactive_viewer` 与 `python -m video_to_movement.simulation`：命令行渲染对比 MP4 或打开交互式 MuJoCo 3D 窗口。
