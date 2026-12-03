# 仿真验证与视频渲染模块 (`simulation`)

基于 MuJoCo 提供离屏渲染与交互式 3D 回放能力：

- `run_kinematic_playback`：运动学逐帧回放，提取真实质心 `subtree_com` 与双脚位置，输出 6 帧诊断拼图 `sim_kinematic_preview.jpg`，开启 `render_video=True` 时导出 H.264 编码的完整视频 `sim_kinematic.mp4`。
- `run_physics_rollout`：`sim_dt` 控制物理步长，`control_dt` 控制 PD 更新间隔，参考动作沿用轨迹帧率。记录倒地、力矩饱和率及跟踪状态，输出 `sim_physics_preview.jpg` 与 `sim_physics.mp4`。
- `render_three_panel_comparison` / `render_side_by_side_comparison`：将原始真人舞蹈视频、视觉提取的 3D 人体骨架序列与 MuJoCo 机器人动作按时间轴同步拼接，导出 H.264 三栏对比视频 `compare_kinematic.mp4`。
- `launch_interactive_viewer` 与 `python -m video_to_movement.simulation`：支持命令行渲染对比 MP4 或打开交互式 MuJoCo 3D 窗口自由旋转/缩放视角观看舞蹈动作。

独立渲染时用 `--out` 指定输出位置。单独使用 `--viewer` 可直接回放轨迹。
