# S17 物理跟踪 RL 精细探索

正式 RL 训练与闭环推理位于 [src/video_to_movement/control](../../src/video_to_movement/control/README.md)。本目录在不改动 `src/` 的前提下，围绕**零跌倒、动作还原、流畅度、自然度**四维指标迭代 SuperMimic 策略，并将全部配置与指标结构化沉淀供数据分析。

## 工具与数据台账

- [tune_rl.py](tune_rl.py)：调用 `control` 公开接口的参数化训练脚本（PD 配置、奖励预设、动作尺度、数据源平衡）。
- [eval_onnx.py](eval_onnx.py)：原生 CPU MuJoCo 四维评估（留出 15 窗口 + 5 条长视频逐关节/分组指标）。
- [collect_results.py](collect_results.py)：自动汇总 `runs/supermimic/` 全部实验配置与结果到 [results_ledger.json](results_ledger.json) 和 [results_ledger.csv](results_ledger.csv)。

## 实验对比（v2–v4，留出集 `lock`/`waack`/`BV1zmKv6UENc`）

| 实验 | PD 策略 | 轮数 | `action_rate` | GPU/CPU 15窗 | 窗 RMSE | 窗 Jerk | `lock` | `waack` | `BV1zm` | `house` Jerk / 前臂 |
| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v2`（当前默认） | `baseline` | 4001 | -0.15 | 14 / 14 | 0.436 | 4762 | 47.9s OK | 47.9s OK | 10.5s 倒 | 3411 / 10.9° |
| `v3a` | `damped_smooth` | 4001 | -2.0 | 13 / 6 | 0.608 | 2039 | 1.5s 倒 | 0.7s 倒 | 1.2s 倒 | 1480 / 71.4° |
| `v3b` | `damped_keep_kp` | 4001 | -0.65 | 13 / 9 | 0.497 | 3452 | 0.6s 倒 | 19.4s 倒 | 12.1s 倒 | 1200 / 15.8° |
| `v3c` | `explicit_safe` | 4001 | -1.1 | 14 / 14 | 0.489 | 2999 | 47.9s OK | 47.9s OK | 16.7s* | 2203 / 11.5° |
| `v4` | `explicit_safe_soft_ankle` | 8001 | -1.4 | 14 / 12 | 0.429 | 2701 | 0.8s 倒 | 31.4s 倒 | 15.3s 倒 | 1546 / 9.4° |

\*`v3c` 在 `BV1zmKv6UENc` 实际站完 19.04s，仅在 16.66s 短暂前倾 `0.72 rad` 触线后自行救回。

## 关键发现（留作后续优化依据）

1. **显式 PD 稳定性边界**：踝关节转动惯量极小（`leg_l5/l6 M_jj=0.005/0.0033`），500 Hz 显式 PD 若 $k_d \cdot \Delta t / M_{jj} > 1$（如 `v3a/v3b` 将踝 `kd` 提至 `3.5–4.0`），CPU 端会触发 250 Hz 锯齿振荡导致 GPU→CPU 失配；满足 $\le 0.6$（`v3c: kd=1.5/1.0`）后 GPU/CPU 完全对齐（14/14）。
2. **踝刚度与平滑权衡**：`v3c` 已将 8 个手臂关节 `jerk` 压至 `535–881 rad/s³`（低于参考人舞），剩余 ~75% 抖动集中于 4 个踝关节；但 `v4` 直接降踝 `kp`（`70/60→45/35`）重新引入轻微 GPU→CPU 失配。后续应在保持高踝刚度 `explicit_safe` 下，重点探索 8k 轮充分收敛或 50→500 Hz 目标插值/一阶滤波。
3. **当前未替换正式权重**：因 `v4` 在 CPU `lock` 跌倒，`data/checkpoints/rl_tracker_roban_s17.onnx` 保持零跌倒更稳健的 `v2`。
