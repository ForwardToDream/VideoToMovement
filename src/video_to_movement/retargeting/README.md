# 重定向模块 (`retargeting`)

基于机型无关的 **U2 统一时空运动动力学求解器**（精确对称块五对角 Cholesky Gauss-Newton），将标准化 `HumanMotionData` 联合求解为 50 Hz `RobotTrajectoryData`。

- [canonical.py](canonical.py)：重力校平、连续视觉/双足可行性置信权重、闭环 `tanh` 偏航角速率限制（同步刚体旋转肢体向量）与平面速度包络。
- [unified_solver.py](unified_solver.py)：`UnifiedKinodynamicRetargeter`，跨全序列联合耦合上肢方向、躯干直立、精确足底零穿地与贴地、heading-frame 支撑多边形 CoM 平衡、关节/膝屈曲保护与 C2 时序平滑；所有形态几何与权重均从 `config/robots/*/*.yaml` 读取。
- [io.py](io.py)：`RobotTrajectoryData` `.pkl` / `.npz` 存取（基座四元数 `xyzw`，关节为 XML 顺序）及兼容 CSV 导出。
- [runner.py](runner.py)：`retarget_human_motion` 与 CLI 入口。

## 运行方式

```bash
.venv/bin/python -m video_to_movement.retargeting \
  --input data/vision_motions/sam3dbody/target/dltv/motion.npz \
  --output-dir runs/manual/dltv/retargeting
```

输出 `retargeted.pkl` 与 `retargeted.csv`。
