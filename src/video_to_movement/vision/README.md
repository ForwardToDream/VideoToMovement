# 视觉识别模块 (`vision`)

从单目 RGB 舞蹈视频提取标准化 Z-up `HumanMotionData`（关节三维坐标、朝向、根节点轨迹与左右脚地面接触状态），并导出 LAFAN1 BVH 供 `leju-gmr` 与重定向模块使用。

## 后端与分工

- **主后端（GPU 时序平滑离线 C++）**：`sam3dbody`（[backends/sam3dbody.py](backends/sam3dbody.py)），调用编译后的 `SAM3DBody-cpp`（`offline_sam_3dbody_render`，YOLO11m-pose + DINOv3-ViT-H FP16 + 迭代精修 + zero-phase 6 Hz 双向滤波）生成 LAFAN1 BVH 并对齐至 Z-up SMPL-24。
- **可选后端（单帧）**：`rtmw3d`（[backends/rtmw3d.py](backends/rtmw3d.py)），基于 `rtmlib.Wholebody3d`（YOLOX-M + RTMW3D-x）。
- **处理链**：`preprocess.py`（30fps 真实重采样）→ `backends/` → `skeleton.py`（连续四元数轴角与 BVH）→ `postprocess.py`（地面归零与迟滞足底接触检测）→ `io.py`（`.npz` 存取）。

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
  --video data/raw_videos/short/pop-short.mp4 \
  --output-dir runs/manual/pop-short/vision
```

输出包括 `motion.npz`、`motion_lafan1.bvh` 和预览。用 `--render-video` 导出完整预览。

## 验证

```bash
.venv/bin/pytest -q tests/test_vision.py tests/test_architecture.py
```
