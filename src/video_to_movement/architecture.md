# 系统架构

## 数据流

```text
RGB 视频 → 二维关键点 → 三维人体运动与足部接触
         → 机器人重定向 → 平滑与动力学可行性检查
         → 运动跟踪 → 仿真验证 → 真机部署
```

共享接口见[数据结构](common/schemas.py)，阶段配置见 [Roban S17](../../config/robots/roban_s17/README.md)。

## 代码依赖

```text
pipeline → 各阶段模块 → common
```

- 实现端到端入口时，由 `pipeline` 组装各阶段并传递共享数据。
- 阶段之间通过共享契约交接。阶段私有的后端适配器、算法和配置解析留在对应模块。
- `common` 存放共享数据契约。新模块默认遵循阶段依赖规则，导入边界由 [test_architecture.py](../../tests/test_architecture.py) 检查。
- `pipeline` 管理单次运行的配置副本、目录和状态。各阶段只接收输入、配置和输出路径。实验定义见[实验索引](../../experiments/README.md)。

## 后端计划

集成计划覆盖 ViTPose / MMPose、WHAM / GVHMR、Leju-GMR / PyRoki、Pinocchio / Crocoddyl、MuJoCo / Isaac Lab 与 ROS 2。各阶段的依赖版本以集成验证为准。
