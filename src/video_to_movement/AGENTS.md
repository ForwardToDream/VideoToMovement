# AGENTS.md

- 跨阶段数据使用 [common/schemas.py](common/schemas.py) 的字段与单位。共享层只维护通用数据契约。
- 接入视觉或机器人后端时明确坐标系、四元数顺序与关节顺序。机器人专用参数放在 [config/](../../config/README.md)。
