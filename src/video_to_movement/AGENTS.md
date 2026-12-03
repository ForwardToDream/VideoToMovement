# AGENTS.md

- 跨阶段数据使用 [common/schemas.py](common/schemas.py) 的字段与单位。共享层只维护通用数据契约。
- 视频姿态推理使用 SAM3DBody-cpp。读取历史动作时保留其来源字段。
- 接入视觉或机器人后端时明确坐标系、四元数顺序与关节顺序。机器人专用参数放在 [config/](../../config/README.md)。
