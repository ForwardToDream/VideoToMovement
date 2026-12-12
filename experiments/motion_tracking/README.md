# S17 物理跟踪

原生 MuJoCo，CPU 单线程。策略读取当前状态、20/200 ms 后的参考和上次动作，50 Hz 修正 21 个目标关节，500 Hz PD 执行。使用仿真基座状态，限仿真实验。

- [环境](tracking.py)按来源和片名排序，每组从末尾每四条留一条测试，单条组只训练。离线检查未通过的动作单独审计。
- [训练](train.py)比较 PPO、TD3 和[可微世界模型](world.py)。后者在线学状态增量，策略通过 5 步预测反传，借鉴 [SuperMimic](https://supermimic.github.io/)。
- [评估](evaluate.py)统一用参考姿态与速度初始化。整片从头测到首次失败，另在每条测试视频均匀取 5 个 3 秒窗口。统计完成率、失败前时长、前 200 ms 关节误差与覆盖数，失败后回报计零。

## 复现

根目录使用已有项目环境和[批量运行](../../src/video_to_movement/pipeline/README.md)生成的可信本地数据。不同预算分目录。

```bash
uv pip install --target runtime/tracking-deps --index https://download.pytorch.org/whl/cpu \
  torch==2.8.0+cpu stable-baselines3==2.7.0 gymnasium==1.2.0
export PYTHONPATH=runtime/tracking-deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
batch=$(ls -t runs/roban_s17_inplace_dance/batch-*.json | head -1)
out=runs/motion_tracking/trial
for method in ppo td3 world; do
  for seed in 0 1 2; do
    .venv/bin/python -m experiments.motion_tracking.train "$batch" "$method" \
      --steps 65536 --seed "$seed" --out "$out/$method-$seed" || exit 1
  done
done
.venv/bin/python -m experiments.motion_tracking.evaluate "$batch" "$out"
```

`summary.json` 汇总样本预算、耗时、内存与留出结果。每次训练保存 `policy.pt`、`evaluation.json`，每条视频保存倒地前的 `executed.npz` 与 `physics.npz`（50 Hz 采样，左右脚法向力 N、XML 顺序关节力矩 N·m）。

首轮每种方法 3 个种子 × 65,536 步。世界模型降低了前 200 ms 关节误差，所有方法均未完成留出集的 3 秒窗口。
