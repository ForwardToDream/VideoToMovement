# 流式实时模仿包 (`streaming_movement`)

面向实时摄像头 / 视频流的**严格因果**全身人形模仿包（与离线包 [video_to_movement](../video_to_movement/README.md) 职责分离，复用 [config/robots/](../../config/README.md) 机型配置）。

## 模块结构

- `filters.py`：零过冲因果抗抖滤波与预设 `build_streaming_filters(preset)`（`balanced` / `fast` / `smooth` / `raw`），含深度各向异性 Huber 门控、有符号速度相干性 One-Euro 及关节空间临界阻尼二阶滤波器。
- `observability.py`：无 `if/else` 的连续分肢可观测性估计（视锥边缘衰减 + 几何/速度自洽）与镜像左右互换表。
- `retargeter.py`：`CausalKinodynamicRetargeter` 单帧运动动力学重定向（< 2 ms CPU），集成连续 MAP 半身/遮挡补全、DCM 支撑多边形平衡、四脚角零穿地及 `TRACKING / HOLD / SAFE_STAND` 状态机。
- `live_buffer.py`：对齐 OpenLET `LiveSonicReferenceProvider` 契约的 50 Hz 环形缓冲区 `LiveSonicReferenceBuffer` 与闭环推理器 `StreamingSonicPolicy`。
- `vision.py`：`MediaPipePoseFrontend` 轻量实时 3D 骨架前端（输出 Z-up SMPL-24 与连续置信度）。
- `__main__.py`：实时交互式 MuJoCo 演示入口。

## 快速运行

```bash
.venv/bin/python -m streaming_movement --camera 0 --filter balanced
.venv/bin/python -m streaming_movement --video path/to/video.mp4 --headless-frames 20
```

窗口快捷键：`f` 切换滤波预设 · `m` 镜像模式 · `1/2` Lite/Full · `l` 缓冲延迟 · `r/Space` 重校准 · `q/ESC` 退出。
