# S17 物理跟踪实验与对照

SuperMimic GenCoord 训练、通用 ONNX 导出与闭环推理已正式升级至 [src/video_to_movement/control](../../src/video_to_movement/control/README.md)，成为[端到端流水线](../../src/video_to_movement/pipeline/README.md)的默认物理执行终点。

## 独立 GPU 训练环境（首次准备）

```bash
up=reference/third_party/control_and_rl; py=runtime/tracking-gpu/bin/python
uv venv --python 3.13 runtime/tracking-gpu
uv pip install --python "$py" --index https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
uv pip install --python "$py" -e "$up/mjlab_research" -e "$up/supermimic" gymnasium==1.2.0 pyyaml warp-lang==1.19.0
```

## 阶段实验结论（留出集 `lock`/`waack`/`BV1zmKv6UENc`）

- **v1（`s17-proprio-4001`，7.1 min）**：替换冗余足底几何为三根平行胶囊根治 FP32 NaN，留出 15 窗口升至 GPU `2.51s (11/15)` / CPU `2.47s (12/15)`，但因缺少手掌刚体与 `motion_body_ori (std=0.4)` 梯度饱和，肘/膝还原偏保守（`joint_rmse ≈ 0.77 rad`）。
- **v2（`s17-dance-v2-4001`，10.1 min，已安装为默认权重）**：挂载虚拟手掌刚体 `hand_l/r_link` 并纳入脚尖共 16 刚体跟踪、重塑奖励（`body_pos w=2.5/std=0.18`、`body_ori w=2.0/std=0.80`）与 `medium` 网络后：
  - 留出 15 窗口达 **GPU `2.92s (14/15)` / 原生 CPU MuJoCo `2.86s (14/15)`**，`joint_rmse` 由 `0.77` 降至 **`0.43 rad`**；
  - 完整留出长视频（CPU）：`lock` **`47.94/47.94s (100%)`, `j_rmse=0.292 rad`**, 前臂方向误差 `28°/30°`；`waack` **`47.94/47.94s (100%)`**；`house` 上肢误差 `0.16 rad`（下一步优化 50 Hz 高频 jerk 流畅度）。

## 对照与基准脚本

- [eval_onnx.py](eval_onnx.py)：原生 CPU MuJoCo ONNX 留出窗口与长视频评估。
- [tracking.py](tracking.py) · [train.py](train.py) · [evaluate.py](evaluate.py)：历史 CPU PPO/TD3 对照基准。
