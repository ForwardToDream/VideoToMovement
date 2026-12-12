# Python 包

## 架构

RGB 视频 → SAM3DBody-cpp 人体动作与足部接触 → 机器人重定向 → 轨迹优化与可行性检查 → RL 闭环物理跟踪（50 Hz ONNX 策略 + 500 Hz PD 内环）→ MuJoCo 物理执行产物与定量评估。

代码依赖为 `pipeline → 阶段模块 → common`。阶段通过共享数据交接，跨模块静态导入走包公开接口，由[架构测试](../../tests/test_architecture.py)检查。算法、后端适配和配置解析归对应阶段。

`pipeline` 组装[实验配置](../../experiments/README.md)并管理运行归档，默认以物理世界可行的 RL 执行轨迹（`simulation/physical_motion.npz/.pkl`）作为正式终点。机型参数见[机器人配置](../../config/README.md)。

优化、控制和回放要求关节列按目标模型的 XML 顺序排列。提供 `joint_names` 时校验顺序，缺省时按 XML 顺序读取旧轨迹。

## 模块入口

| 任务 | 入口 |
| --- | --- |
| 端到端运行全流程 | [pipeline/](pipeline/README.md) |
| 修改跨阶段数据、机器人配置或文件格式 | [common/](common/__init__.py) |
| 从视频提取人体动作 | [vision/](vision/README.md) |
| 将人体动作映射为机器人轨迹 | [retargeting/](retargeting/README.md) |
| 平滑轨迹或检查可行性 | [trajectory_opt/](trajectory_opt/README.md) |
| 训练/部署 RL 物理跟踪与 PD 控制 | [control/](control/README.md) · [simulation/](simulation/README.md) |
| 计算动作或稳定性指标 | [evaluation/](evaluation/README.md) |
