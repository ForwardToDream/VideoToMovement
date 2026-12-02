# 视觉识别模块 (`vision`)

从单目 RGB 舞蹈视频提取标准化 Z-up `HumanMotionData`（关节三维坐标、朝向、根节点轨迹与左右脚地面接触状态），并支持导出 LAFAN1 BVH 供 `leju-gmr` 直接使用。

## 后端与分工

- **主后端（免登录开源）**：`rtmw3d`（[backends/rtmw3d.py](backends/rtmw3d.py)），基于 `rtmlib.Wholebody3d`（YOLOX-M + RTMW3D-x，133 个全身/手/足部 3D 关键点）。
- **扩展后端**：`gvhmr` 只读适配器（[backends/gvhmr.py](backends/gvhmr.py)），支持加载 `hmr4d_results.pt` 并对齐至 Z-up。
- **处理链**：`preprocess.py`（30fps 真实重采样）→ `skeleton.py`（针孔反投影至 Z-up、SMPL-24 合成、连续四元数轴角与 BVH 导出）→ `postprocess.py`（地面归零、原地约束、迟滞足底接触检测）→ `io.py`（`.npz` 存取）。

## 运行方式

```bash
.venv/bin/python -m video_to_movement.vision \
  --video data/raw_videos/short/pop_gPO_sBM_c01_d10_mPO0_ch01.mp4 \
  --config config/robots/roban_s17/vision.yaml
```

默认输出至 `data/human_motion/<video_stem>/`：
- `motion.npz`：标准化 [HumanMotionData](../common/schemas.py)
- `motion_lafan1.bvh`：LAFAN1 Y-up BVH 序列
- `preview_2d3d.jpg`：6 时刻 2D 骨架叠加 + 3D 正/侧视图与接触指示拼图（加 `--render-video` 可输出完整对比视频）

## 验证

```bash
.venv/bin/pytest -q tests/test_vision.py tests/test_architecture.py
```
