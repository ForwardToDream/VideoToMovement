# 仿真验证与视频渲染模块 (`simulation`)

基于 MuJoCo 提供离屏渲染与交互式 3D 回放能力，拆分为 `rollout.py`（回放/物理推进）与 `video.py`（3D 骨架与多宫格合成）：

- `run_kinematic_playback`：运动学逐帧回放，提取真实质心 `subtree_com` 与双脚位置，支持 `foot_bodies`、自定义 `hud_label` 与可选 H.264 转码。
- `run_physics_rollout`：以 `sim_dt` 推进物理，支持 `compute_ctrl_fn`（PD 基线）或 `state_ctrl_fn` + `policy_dt`（50 Hz 闭环 RL 策略 + 500 Hz 内环），记录倒地、力矩饱和率与实际执行轨迹。
- `render_four_panel_comparison`：合成唯一 2×2 四宫格 H.264 对比视频（原视频 | 视觉 3D 骨架 / 运动学参考 | RL 物理执行），按时间戳同步 RL 与原视频，缺失项自动占位；另保留 `render_three_panel_comparison` / `render_side_by_side_comparison` 供独立脚本调用。
- `launch_interactive_viewer` 与 `python -m video_to_movement.simulation`：按需从任意 `.pkl` 轨迹单独导出视频或打开交互式 MuJoCo 3D 窗口。
