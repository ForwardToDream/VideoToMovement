# S17 物理跟踪

## SuperMimic

[机型与动作适配](s17.py)使用[官方训练器](https://github.com/HybridRobotics/supermimic)与 `mjlab_research`（[下载入口](../../scripts/setup/README.md)）。

- **稳定性修复**：原 `biped_s17.xml` 单脚 11 个重叠共面几何（含圆柱与重复脚尖球）在 MuJoCo-Warp FP32 Cholesky 求解器下会触发单环境 NaN 并污染归一化器。现替换为与原鞋底包络一致的三根平行足底胶囊（`z=-0.040`）、移除圆柱/冗余球体并设非足部 `condim=1`，实现零 NaN、约 5.3k steps/s。
- **通用部署**：支持 `proprio`（4 帧历史）与 `rep_state`，训练后自动导出不绑定单条动作的 `policy.onnx` + `policy_meta.json`，可直接通过 `--rl-policy` 或 `data/checkpoints/rl_tracker_roban_s17.onnx` 嵌入[正式流水线](../../src/video_to_movement/pipeline/README.md)。

```bash
# 独立 GPU 环境
up=reference/third_party/control_and_rl; py=runtime/tracking-gpu/bin/python
uv venv --python 3.13 runtime/tracking-gpu
uv pip install --python "$py" --index https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
uv pip install --python "$py" -e "$up/mjlab_research" -e "$up/supermimic" gymnasium==1.2.0 pyyaml warp-lang==1.19.0

# 训练、GPU 评估与未修改原生 CPU MuJoCo ONNX 评估
export PYTHONPATH=src TORCH_COMPILE_DISABLE=1 XDG_CACHE_HOME="$PWD/runtime/sm-cache"
batch=$(ls -t runs/roban_s17_inplace_dance/batch-*.json | head -1)
out=runs/supermimic/s17-proprio-4001
"$py" -m experiments.motion_tracking.s17 "$batch" --out "$out" --iterations 4001
"$py" -m experiments.motion_tracking.s17_eval "$out"
MUJOCO_GL=egl .venv/bin/python -m experiments.motion_tracking.eval_onnx "$out" --full-clips
```

**阶段结论（留出集 `lock`/`waack`/`BV1zmKv6UENc`）**：15 个 3 秒窗口由基线 `0.55–0.77s (0/15)` 提升至 GPU `2.51s (11/15)` 与原生 CPU MuJoCo `2.47s (12/15)`；长视频 `waack` 存活 `47.94/47.94s (100%)`、`lock` `22.20s`、`BV1zmKv6UENc` `12.10s`。当前已过平衡关（`joint_rmse ≈ 0.77 rad`），后续重点提升上肢姿态精细还原。

## 对照

[环境与划分](tracking.py) · [PPO/TD3](train.py) · [原生评估](evaluate.py) · [ONNX 评估](eval_onnx.py)。
