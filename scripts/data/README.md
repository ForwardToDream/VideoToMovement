# 脏数据与残缺肢体压测数据生成 (`scripts/data/`)

用于从干净的 `motion.npz` 缓存或原始 RGB 视频确定性合成“脏视觉 / 残缺肢体 / 遮挡 / 深度抖动 / 卡顿掉帧”压力测试集，产物格式与离线/流式流水线完全兼容。

## 3D 骨架脏数据（离线 & 流式）

```bash
.venv/bin/python scripts/data/generate_corrupted_motions.py \
  --input data/vision_motions/sam3dbody/target/dltv/motion.npz \
  --out-dir runtime/stress_datasets/dltv_dirty
```

内置场景（`--scenarios` 可筛选）：
- `lower_body_hallucination`：下半身劈叉/折叠/错位幻觉
- `heavy_depth_jitter`：单目深度轴（X）重度高频颤抖 + 深度呼吸漂移
- `burst_glitches_lr_flip`：1–2 帧 0.55 m 肢体瞬移 + 左右肢体瞬时互换
- `low_fps_stutter`：模拟低算力端 8–12 Hz 不规则掉帧卡顿
- `combo_partial_and_jitter`：下半身幻觉 + 深度颤抖 + 瞬移叠加

生成的 `motion.npz` 可直接喂给离线流水线（`--motion`）验证鲁棒性。

## RGB 视频遮挡与裁切（流式视觉前端）

```bash
.venv/bin/python scripts/data/generate_corrupted_motions.py \
  --video path/to/video.mp4 \
  --out-dir runtime/stress_datasets/video_occluded
```

内置场景：`waist_up_crop`（半身构图）、`desk_occluder`（桌面遮挡下半身）、`walk_in_out_zoom`（全身↔半身平滑推拉）、`one_side_occluded`（单侧遮挡）。
