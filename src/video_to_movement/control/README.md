# 稳定控制模块 (`control`)

提供关节空间 PD 控制基线与硬件安全限幅（后续扩展 WBC / TSID 与强化学习全身跟踪策略）。

用 `load_control_config(control_yaml, robot_yaml)` 读取配置，再用 `JointPDController.from_config(config)` 创建控制器。

`compute_torques` 接收 XML 关节顺序的当前位置、速度与目标，返回执行器顺序的力矩和 XML 顺序的饱和掩码。
