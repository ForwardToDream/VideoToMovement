# 稳定控制模块 (`control`)

提供关节空间 PD 控制基线与硬件安全限幅（后续扩展 WBC / TSID 与强化学习全身跟踪策略）。

- [config.py](config.py)：加载 `control_roban_s17.yaml` 与 `robot_roban_s17.yaml`
- [pd.py](pd.py)：`JointPDController`，负责计算期望力矩、软限位保护、力矩限幅以及从 `xml_order`（腰部在索引 0）到 `actuator_order`（双腿 0..11、腰部 12）的索引重排
