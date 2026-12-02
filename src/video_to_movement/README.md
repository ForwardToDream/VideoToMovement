# Python 包

| 任务 | 入口 |
| --- | --- |
| 端到端运行全流程 | [pipeline/](pipeline/README.md) |
| 修改跨阶段数据契约 | [common/schemas.py](common/schemas.py) |
| 从视频提取人体动作 | [vision/](vision/README.md) |
| 将人体动作映射为机器人轨迹 | [retargeting/](retargeting/README.md) |
| 平滑轨迹或检查可行性 | [trajectory_opt/](trajectory_opt/README.md) |
| 接入跟踪控制或仿真 | [control/](control/README.md) · [simulation/](simulation/README.md) |
| 计算动作或稳定性指标 | [evaluation/](evaluation/README.md) |

新增实现时在对应目录维护入口、输入输出与验证方法，依赖边界由 [architecture.md](architecture.md) 与架构测试约束。
