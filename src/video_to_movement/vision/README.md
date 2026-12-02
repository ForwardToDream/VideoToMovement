# 视觉选型

- 二维关键点 · ViTPose、MMPose
- 三维人体运动与全局轨迹 · WHAM、GVHMR，参考 SLAHMR 与 TRAM
- 人体模型 · SMPL、SMPL-X

比较各方法的输入、输出、精度与部署要求。舞蹈场景重点验证快速动作、遮挡、转身和抖动，以及根节点运动与左右脚接触估计。输出对齐 [HumanMotionData](../common/schemas.py)。
