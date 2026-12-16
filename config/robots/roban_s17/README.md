# Roban S17

[默认流水线](pipeline_roban_s17.yaml) 引用以下 OpenLET `biped_s17` 配置：

| 配置 | 用途 |
| --- | --- |
| [pipeline](pipeline_roban_s17.yaml) | 端到端阶段配置组装与归档目录 |
| [robot](robot_roban_s17.yaml) | OpenLET `scene_rl.xml` 路径、形态几何、21 关节限位/力矩、XML 顺序与默认站姿 |
| [vision](vision.yaml) | 固定机位姿态恢复、后处理与足部接触 |
| [retargeting](retargeting_roban_s17.yaml) | U2 统一时空运动动力学（Kinodynamic）求解参数 |
| [trajectory_opt](trajectory_opt_roban_s17.yaml) | 50 Hz 重采样与硬物理可行性审计配置 |
| [control](control_roban_s17.yaml) | 1000 Hz MuJoCo、OpenLET PD 增益、SONIC 5 输入 ONNX 契约与 49 列 CSV 导出 |

- OpenLET `biped_s17.xml`：`base_link` 为骨盆，`torso` 含 `imu` 站点并通过 `waist_yaw_joint` 连接；21 身体关节 `qpos[7:28]` 与执行器 1:1 对应，`qpos[28:30]` 为 2 个被动头部关节。
- SONIC 策略采用交错关节顺序且 `waist_yaw_joint` 方向取反（`-1.0`），全部特定机型参数均在此目录 YAML 中声明。
