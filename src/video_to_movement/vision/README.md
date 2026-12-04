# 视觉识别模块 (`vision`)

从单目 RGB 舞蹈视频提取标准化 Z-up `HumanMotionData`（关节三维坐标、朝向、根节点轨迹与左右脚地面接触状态），并导出 LAFAN1 BVH 供 `leju-gmr` 与重定向模块使用。

## 视觉后端

[SAM3DBody-cpp](backends/sam3dbody.py) 调用 `offline_sam_3dbody_render`，输出 LAFAN1 BVH，对齐至 Z-up SMPL-24 后，通过分轴深度平滑与足部支撑锚定（[postprocess.py](postprocess.py)）消除前后呼吸抖动并估计足部接触。RTMW3D 已废弃，历史 `motion.npz` 可继续读取。

## 运行方式

在 Python 环境中执行 `python -m pip install -e '.[vision,retargeting]'`，并准备 FFmpeg。SAM3DBody 还需要 CUDA、OpenCV 开发库、ONNX Runtime GPU C++ SDK 和上游模型。初始化脚本提供源码快照，上游模型与构建入口见[源码说明](../../../reference/third_party/README.md)。

按[视觉配置](../../../config/robots/roban_s17/vision.yaml)放置模型和 SDK，再构建离线程序。

```bash
cmake -S reference/third_party/vision/SAM3DBody-cpp -B runtime/sam3dbody/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
  -DONNX_RUNTIME_DIR="$PWD/runtime/sam3dbody/onnxruntime-gpu-1.32.0"
cmake --build runtime/sam3dbody/build --target offline_sam_3dbody_render
```

已迁移的旧构建可沿 `data/checkpoints/sam3dbody_build` 兼容路径执行增量构建。

```bash
.venv/bin/python -m video_to_movement.vision \
  --video data/raw_videos/short
```

传入目录或省略 `--output-dir` 时，自动按后端写入 `data/vision_motions/<backend>/`（已缓存且 SHA-256 一致自动跳过，加 `--force` 强制重提）；传 `--output-dir` 则按单视频模式导出。`--render-video` 可同时生成诊断视频。

## 验证

```bash
.venv/bin/pytest -q tests/test_vision.py tests/test_architecture.py
```
