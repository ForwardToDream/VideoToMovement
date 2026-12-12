# S17 物理跟踪

## SuperMimic

[机型与动作适配](s17.py)使用[官方训练器](https://github.com/HybridRobotics/supermimic)及其配套 mjlab_research。GenCoord、世界模型、策略、价值网络和奖励均来自上游。[论文](https://arxiv.org/abs/2610.28480)与源码通过[首次下载](../../scripts/setup/README.md)获取。

S17 采用 XML 顺序的 21 个关节、wxyz、世界系根速度、50 Hz 动作和 500 Hz 仿真。单卡缩减至 256 个环境，模型与策略批量为 128/256。保留 8 步模型窗口和每步 0.4 次更新。策略预测长度取论文图 4 的 16 步。8、16、32 步均出现过 NaN，当前仅验证短跑。

从根目录使用可信的[批量运行结果](../../src/video_to_movement/pipeline/README.md)。首次准备独立环境。

```bash
up=reference/third_party/control_and_rl
py=runtime/tracking-gpu/bin/python
uv venv --python 3.13 runtime/tracking-gpu
uv pip install --python "$py" --index https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
uv pip install --python "$py" -e "$up/mjlab_research" -e "$up/supermimic" gymnasium==1.2.0 pyyaml warp-lang==1.19.0
```

训练和[留出评估](s17_eval.py)仅写本地。短跑验证链路，使用新目录。

```bash
export PYTHONPATH=src TORCH_COMPILE_DISABLE=1 XDG_CACHE_HOME="$PWD/runtime/sm-cache"
py=runtime/tracking-gpu/bin/python
batch=$(ls -t runs/roban_s17_inplace_dance/batch-*.json | head -1)
out=runs/supermimic/trial
"$py" -m experiments.motion_tracking.s17 "$batch" --out "$out" --iterations 61 --horizon 16
"$py" -m experiments.motion_tracking.s17_eval "$out"
```

`input.json` 记录版本、配置与整片划分。权重通过有限值检查后写 `completed.json`。`test.json` 记录每条留出视频 5 个 3 秒窗口，按上游高度与朝向终止条件统计。

## 对照

[环境与数据划分](tracking.py) · [PPO / TD3 训练](train.py) · [原生 MuJoCo 评估](evaluate.py)。使用 stable-baselines3 2.7.0。控制接口和失败判据与 SuperMimic 不同，结果分开报告。
