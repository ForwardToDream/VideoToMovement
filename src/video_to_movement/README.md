# Python 包

## 架构

RGB 视频 → SAM3DBody-cpp 人体动作与足部接触 → U2 统一时空运动动力学重定向（50 Hz）→ 硬物理可行性审计 → OpenLET SONIC 闭环物理跟踪（50 Hz 5 输入 ONNX + 1000 Hz PD 内环）→ MuJoCo 物理执行产物、49 列实机部署 CSV 与定量评估。

代码依赖为 `pipeline → 阶段模块 → common`。阶段通过共享数据交接，跨模块静态导入走包公开接口，由[架构测试](../../tests/test_architecture.py)检查。所有特定机器人参数、几何、关节顺序与控制契约均存放于[机器人配置](../../config/README.md)，源码保持机型无关。

`pipeline` 组装流水线配置并管理运行归档，默认以物理世界可行的 SONIC 执行轨迹（`simulation/physical_motion.npz/.pkl`）与实机部署 CSV（`simulation/sonic_motion_50fps.csv`）作为正式终点。

## 模块入口

| 任务 | 入口 |
| --- | --- |
| 端到端运行全流程 | [pipeline/](pipeline/README.md) |
| 修改跨阶段数据、机器人配置或文件格式 | [common/](common/__init__.py) |
| 从视频提取人体动作 | [vision/](vision/README.md) |
| U2 统一运动动力学重定向 | [retargeting/](retargeting/README.md) |
| 重采样与硬物理可行性审计 | [trajectory_opt/](trajectory_opt/README.md) |
| OpenLET SONIC 物理跟踪与 PD 控制 | [control/](control/README.md) · [simulation/](simulation/README.md) |
| 计算动作或稳定性指标 | [evaluation/](evaluation/README.md) |
