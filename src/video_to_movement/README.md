# Python 包

| 任务 | 入口 |
| --- | --- |
| 修改跨阶段数据契约 | [common/schemas.py](common/schemas.py) |
| 从视频提取人体动作 | [vision/](vision/README.md) |
| 将人体动作映射为机器人轨迹 | [retargeting/](retargeting/README.md) |
| 平滑轨迹或检查可行性 | [trajectory_opt/](trajectory_opt/README.md) |
| 接入跟踪控制或仿真 | [control/](control/README.md) · [simulation/](simulation/) |
| 计算动作或稳定性指标 | [evaluation/](evaluation/) |

已实现共享数据契约，阶段模块仍是骨架。新增实现时在对应目录维护入口、输入输出与验证方法。

[模块依赖与数据流](architecture.md)
