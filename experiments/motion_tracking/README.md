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

- 替换 `biped_s17.xml` 冗余重叠足部几何为三根平行足底胶囊（`z=-0.040`）并设非足部 `condim=1` 后，根治 MuJoCo-Warp FP32 NaN，速度达 `5.38k steps/s`。
- 4001 轮训练（`runs/supermimic/s17-proprio-4001`，7.1 min）：15 个 3 秒留出窗口从基线（PD/PPO/TD3 `0.55–0.59s, 0/15`；原 SuperMimic `0.77s, 0/15`）升至 GPU `2.51s (11/15)`、未修改原生 CPU MuJoCo ONNX `2.47s (12/15)`；长视频 `waack` 存活 `47.94/47.94s (100%)`、`lock` `22.20s`、`BV1zmKv6UENc` `12.10s`。

## 对照与基准脚本

- [eval_onnx.py](eval_onnx.py)：在未修改原生 CPU MuJoCo 上批量评估导出 ONNX 策略的 3s 留出窗口与完整长视频。
- [tracking.py](tracking.py) · [train.py](train.py) · [evaluate.py](evaluate.py)：历史 CPU PPO / TD3（stable-baselines3）对照基准。
