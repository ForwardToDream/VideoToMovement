# Roban S17

[原地舞蹈流程](../../../experiments/roban_s17_inplace_dance/pipeline.yaml) 引用以下配置。

| 配置 | 用途 |
| --- | --- |
| [robot](robot_roban_s17.yaml) | 21 个关节的名称、轴向、限位、力矩与排序 |
| [vision](vision.yaml) | 固定机位姿态恢复与足部接触 |
| [retargeting](retargeting_roban_s17.yaml) | Leju-GMR、PyRoki 与 IK |
| [trajectory_opt](trajectory_opt_roban_s17.yaml) | B-spline 平滑、节奏与稳定性约束 |
| [control](control_roban_s17.yaml) | MuJoCo、PD、WBC 与 RL 跟踪 |

- XML 的 `qpos[7:]` 腰关节在索引 0，执行器顺序在索引 12。转换使用 `xml_to_actuator_indices`。
- MuJoCo 四元数使用 `wxyz`，Leju-GMR 导出使用 `xyzw`。
- 每侧手臂 4 DoF，头部固定。左右髋首关节为 45° 斜轴，按 XML 或 URDF 轴向建模。

[Leju-GMR 接口分析](../../../src/video_to_movement/retargeting/leju_gmr_analysis.md)
