# 流式实时模仿包 (`streaming_movement`)

面向实时摄像头与模拟相机流的**严格因果**全身人形模仿包（与离线包 [video_to_movement](../video_to_movement/README.md) 职责分离，产物与评测报告格式完全对齐离线流水线）。

## 模块结构

- `camera_stream.py`：统一相机流抽象 `CameraFrame`，支持模拟 RGB 相机流 `SimulatedVideoCameraStream`（支持帧率、丢帧、抖动与实时节拍）、模拟 3D 骨架流 `SimulatedSkeletonCameraStream` 及本地摄像头 `LiveWebcamStream`。
- `vision.py`：`MediaPipePoseFrontend` 轻量实时 3D 骨架前端（输出 Z-up SMPL-24 与连续置信度）。
- `filters.py` & `observability.py`：零过冲因果抗抖滤波（`balanced / fast / smooth / raw`）与无 `if/else` 连续分肢可观测性估计。
- `retargeter.py`：`CausalKinodynamicRetargeter` 单帧因果运动动力学重定向（< 2 ms CPU）。
- `live_buffer.py`：对齐 OpenLET `LiveSonicReferenceProvider` 的 50 Hz 环形缓冲与闭环推理器 `StreamingSonicPolicy`。
- `pipeline.py`：`run_streaming_pipeline` / `run_streaming_batch`，逐帧消费模拟相机流并在 `runs/<experiment>/<run_id>/` 输出与离线一致的 `manifest.json`、`report.json`、`vision/motion.npz`、`retargeting/retargeted_motion.npz`、`simulation/physical_motion.npz/.pkl`、`sonic_motion_50fps.csv`、`sim_physics_rl_preview.jpg` 及可选四宫格 `comparison.mp4`。
- `live_demo.py` & `__main__.py`：统一 CLI（默认模拟相机归档，传 `--camera` 或 `--live` 启动交互式实时窗口）。

## 快速运行

```bash
# 模拟相机流（产物与离线流水线完全一致）
MUJOCO_GL=egl .venv/bin/python -m streaming_movement \
  --video runtime/streaming_lab/videos/house.mp4 --filter balanced --render-video

# 模拟 3D 骨架相机流（单条或批量目录）
MUJOCO_GL=egl .venv/bin/python -m streaming_movement \
  --motion data/vision_motions/sam3dbody/target/dltv/motion.npz

# 实时摄像头交互窗口（快捷键 f/m/1/2/l/r/q）
MUJOCO_GL=egl .venv/bin/python -m streaming_movement --camera 0 --filter balanced
```
