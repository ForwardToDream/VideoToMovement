# 视觉识别模块 (`vision`)

从单目 RGB 舞蹈视频提取标准化 Z-up `HumanMotionData`（关节三维坐标、朝向、根节点轨迹与左右脚地面接触状态），并导出 LAFAN1 BVH 供 `leju-gmr` 与重定向模块使用。

## 后端与分工

- **主后端（GPU 时序平滑离线 C++）**：`sam3dbody`（[backends/sam3dbody.py](backends/sam3dbody.py)），调用编译后的 `SAM3DBody-cpp`（`offline_sam_3dbody_render`，YOLO11m-pose + DINOv3-ViT-H FP16 + 迭代精修 + zero-phase 6 Hz 双向滤波）生成 LAFAN1 BVH 并对齐至 Z-up SMPL-24。
- **备用后端（轻量单帧）**：`rtmw3d`（[backends/rtmw3d.py](backends/rtmw3d.py)），基于 `rtmlib.Wholebody3d`（YOLOX-M + RTMW3D-x）。
- **处理链**：`preprocess.py`（30fps 真实重采样）→ `backends/` → `skeleton.py`（连续四元数轴角与 BVH）→ `postprocess.py`（地面归零与迟滞足底接触检测）→ `io.py`（`.npz` 存取）。

## 运行方式

```bash
.venv/bin/python -m video_to_movement.vision \
  --video data/raw_videos/short/pop_gPO_sBM_c01_d10_mPO0_ch01.mp4 \
  --config config/robots/roban_s17/vision.yaml
```

默认输出至 `data/human_motion/<video_stem>/`：`motion.npz`、`motion_lafan1.bvh` 与 `preview_2d3d.jpg`（加 `--render-video` 导出 H.264 预览 `preview_2d3d.mp4`）。

## 验证

```bash
.venv/bin/pytest -q tests/test_vision.py tests/test_architecture.py
```
