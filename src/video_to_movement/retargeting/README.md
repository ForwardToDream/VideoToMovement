# 重定向模块 (`retargeting`)

基于机型无关的 **U2 统一时空运动动力学求解器**（精确对称块五对角 Cholesky Gauss-Newton），将标准化 `HumanMotionData` 联合求解为 50 Hz `RobotTrajectoryData`。

- [purify.py](purify.py)：零相移经验贝叶斯感知净化（Donoho MAD 噪声底自测、5 帧 Huber 去毛刺、信噪比自适应各向异性平滑、高抬腿安全的连续逐肢体可观测度与残缺下肢站姿补全）。
- [canonical.py](canonical.py)：重力校平、连续视觉/双足可行性权重、零阈值连续高度-速度互补接触与严格自由落体门控（平滑后主导支撑归一化）、软饱和摆动脚净空目标、闭环 `tanh` 偏航限速及 C1 分段平面速度包络。
- [unified_solver.py](unified_solver.py)：`UnifiedKinodynamicRetargeter`，跨全序列联合耦合上肢方向、躯干直立、精确足底零穿地与贴地/摆动、MuJoCo 碰撞几何自碰撞排斥、提前平滑展开的连续支撑包络与双向 DCM 动态 CoM 包络、Huber 有界支撑防滑、无粘滞加速度平滑与关节/膝屈曲保护；所有形态几何与权重均从 `config/robots/*/*.yaml` 读取。
- [io.py](io.py)：`RobotTrajectoryData` `.pkl` / `.npz` 存取（基座四元数 `xyzw`，关节为 XML 顺序）及兼容 CSV 导出。
- [runner.py](runner.py)：`retarget_human_motion` 与 CLI 入口。

## 运行方式

```bash
.venv/bin/python -m video_to_movement.retargeting \
  --input data/vision_motions/sam3dbody/target/dltv/motion.npz \
  --output-dir runs/manual/dltv/retargeting
```

输出 `retargeted.pkl` 与 `retargeted.csv`。
