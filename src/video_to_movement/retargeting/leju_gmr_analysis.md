# Leju-GMR 接口

基于 GMR 的乐聚机型适配。Roban S17 使用 [项目配置](../../../config/robots/roban_s17/README.md)。

[本地源码](../../../reference/third_party/retargeting/leju-gmr/) · [下载方法](../../../scripts/setup/README.md)

## 1. 核心架构与求解器

- **核心类**：`GeneralMotionRetargeting`（[`general_motion_retargeting/motion_retarget.py`](../../../reference/third_party/retargeting/leju-gmr/general_motion_retargeting/motion_retarget.py)）
- **运动学与微分 IK 后端**：`mink` + `mujoco` + `qpsolvers`（默认 QP 求解器 `daqp`，阻尼 `damping = 0.5`，单帧最大迭代 `max_iter = 10`）
- **主要约束与正则项**：
  - `mink.ConfigurationLimit`（关节角度硬限位，初始化时主动夹紧 `qpos` 至 `jnt_range` 内）
  - 可选 `mink.VelocityLimit`（默认 `3*pi` rad/s）
  - 可选 `mink.CollisionAvoidanceLimit`（当前针对 `aelos` 配置了手-腿/手-躯干碰撞对）
  - 可选 `mink.PostureTask`（`posture_weight`，防止站立姿态漂移至关节限位）
- **尺度归一化**：根据 `actual_human_height / ik_config["human_height_assumption"]` 缩放 `human_scale_table`，在局部坐标系下对人体骨骼位置缩放，再还原到全局坐标系。

## 2. 支持的机器人型号与自由度（`params.py` & MuJoCo XML 实测）

`general_motion_retargeting/params.py` 的 `ROBOT_XML_DICT` 共注册了 **6 种机型**（均包含 1 个浮动基座 `free` 关节，对应 `qpos[:7]`）：

| 机器人 (`--robot`) | XML 模型路径 | 浮动基座 Body (`ROBOT_BASE_DICT`) | XML 非自由关节数 (`nv-6`) | PKL/CSV 导出 DoF 数 | 关节分组构成（XML 顺序） |
| --- | --- | --- | --- | --- | --- |
| `roban_s14` | `assets/roban_s14/biped_s14.xml` | `waist_yaw_link` | **21** | **21**（`bvh_to_pkl.py`） | 腰 `1` + 左腿 `6` + 右腿 `6` + 左臂 `4` + 右臂 `4` |
| `roban_s17` | `assets/biped_s17/xml/biped_s17.xml` | `base_link` | **21** | **21**（`bvh_to_pkl.py` / `smplx_to_robot.py`） | 腰 `1` + 左腿 `6` + 右腿 `6` + 左臂 `4` + 右臂 `4` |
| `kuavo_s45` | `assets/kuavo_s45/biped_s45_collision.xml` | `base_link` | **28** | **28**（`smplx_to_robot.py`） | 左腿 `6` + 右腿 `6` + 左臂 `7` + 右臂 `7` + 头 `2` |
| `kuavo_s52` | `assets/kuavo_s52/biped_s52.xml` | `base_link` | **29** | **27**（`bvh_to_pkl.py` 裁剪头部2轴） | 左腿 `6` + 右腿 `6` + 腰 `1` + 左臂 `7` + 右臂 `7` + 头 `2` |
| `kuavo_s54` | `assets/kuavo_s54/xml/biped_s54.xml` | `base_link` | **29** | **27**（`bvh_to_pkl.py`） / **29**（`smplx_to_robot.py`） | 左腿 `6` + 右腿 `6` + 腰 `1` + 左臂 `7` + 右臂 `7` + 头 `2` |
| `aelos` | `assets/aelos/xml/aelos.xml` | `robot_base` | **16** | **16**（`bvh_to_robot.py` -> `pkl_to_csv.py`） | XML: 右臂 `3` + 左臂 `3` + 右腿 `5` + 左腿 `5`（CSV 重排为 Leg `10` -> Arm `6`） |

> **关键发现（接口差异警示）**：
> - `scripts/bvh_to_pkl.py` 与 `scripts/pkl_to_csv.py` 对 `kuavo_s52` / `kuavo_s54` 显式投影为 `Leg(12) + Waist(1) + Arm(14) = 27` DoF，忽略 XML 末尾的 2 个头部关节（`zhead_1_joint`, `zhead_2_joint`）。
> - `scripts/smplx_to_robot.py` 与 `scripts/gvhmr_to_robot.py` 直接保存 `qpos[7:]`，因此对 `kuavo_s54` 会输出 **29** 个 DoF（包含头部 2 个关节），若后续送入 `pkl_to_csv.py` 会触发 `expected 27` 校验报错，需在适配器层显式切片或对齐。

## 3. 各机型详细关节名称与顺序（来自 XML 解析）

### 3.1 `roban_s14` / `roban_s17`（21 DoF）
- **XML 与 `bvh_to_pkl.py` 顺序差异**：
  - XML 顺序：`[0] waist_yaw_joint`, `[1..6] leg_l1_joint..leg_l6_joint`, `[7..12] leg_r1_joint..leg_r6_joint`, `[13..16] zarm_l1_joint..zarm_l4_joint`, `[17..20] zarm_r1_joint..zarm_r4_joint`
  - **注意**：`bvh_to_pkl.py` 和 `pkl_to_csv.py` 中的 `ROBOT_LAYOUT_SPECS` 使用默认连续索引 `leg_dof=12, waist_dof=1, arm_dof=8`，假定 `qpos[7:]` 是 `Leg(0..11) -> Waist(12) -> Arm(13..20)`；而当前 `biped_s17.xml` / `biped_s14.xml` 中 `waist_yaw_joint` 位于索引 `0`！`README.md` 第 215–219 行写明了 CSV 第 8 列为 `waist_yaw_joint`、第 9–20 列为腿、第 21–28 列为臂（即与 XML 顺序一致），但 `bvh_to_pkl.py` 的 `ordered_indices` 顺序拼接代码在 `roban_s14`/`roban_s17` 上并未覆盖 `waist_indices=(0,), leg_indices=tuple(range(1, 13))`——**二次开发或直接调用 `pkl_to_csv.py` 时务必核实该索引顺序**。

### 3.2 `kuavo_s45`（28 DoF）
`leg_l1..l6_joint` (6) -> `leg_r1..r6_joint` (6) -> `zarm_l1..l7_joint` (7) -> `zarm_r1..r7_joint` (7) -> `zhead_1..2_joint` (2)。无 `waist_yaw_joint`。

### 3.3 `kuavo_s52` / `kuavo_s54`（29 DoF XML / 27 DoF CSV）
`leg_l1..l6_joint` (6) -> `leg_r1..r6_joint` (6) -> `waist_yaw_joint` (1) -> `zarm_l1..l7_joint` (7) -> `zarm_r1..r7_joint` (7) -> `zhead_1..2_joint` (2)。

### 3.4 `aelos`（16 DoF）
- XML 顺序：`jointRarm1..3` (0..2), `jointLarm1..3` (3..5), `jointRleg1..5` (6..10), `jointLleg1..5` (11..15)
- `pkl_to_csv.py` 重排顺序（`Leg -> Arm`）：`jointRleg1..5`, `jointLleg1..5`, `jointRarm1..3`, `jointLarm1..3`（即 `ordered_indices = (6..15, 0..5)`）。

## 4. 支持的输入源与 IK 配置矩阵（`IK_CONFIG_DICT`）

| 输入格式 (`src_human`) | 对应脚本入口 | 已配置的支持机型 |
| --- | --- | --- |
| `smplx` (AMASS `.npz` / `.pkl`) | `scripts/smplx_to_robot.py` | `kuavo_s45`, `kuavo_s54`, `roban_s17`（注：`smplx_to_robot.py` argparse 允许 `roban_s14`/`kuavo_s52`，但 `IK_CONFIG_DICT["smplx"]` 仅配置了前 3 款） |
| `smplx`（GVHMR 预测 `.pt`） | `scripts/gvhmr_to_robot.py` | 脚本内部复用 `src_human="smplx"`，argparse 默认仅列 `roban_s14`, `kuavo_s52`，实际应与 `smplx` 表对齐（`kuavo_s45`, `kuavo_s54`, `roban_s17`） |
| `smpl` | `scripts/smpl_to_robot.py` | `kuavo_s45`, `kuavo_s54`, `roban_s17` |
| `bvh_leju` | `scripts/bvh_to_pkl.py` | `roban_s14`, `roban_s17`, `kuavo_s52`, `kuavo_s54` |
| `bvh_lafan1` | `scripts/bvh_to_pkl.py` / `bvh_to_robot.py` | `roban_s14`, `roban_s17`, `kuavo_s52`, `kuavo_s54` |
| `bvh_qmai` | `scripts/bvh_to_pkl.py` / `bvh_to_robot.py` | `roban_s17`, `aelos` |
| `bvh_qingtong` | `scripts/bvh_to_robot.py` | `aelos` |

## 5. 输出数据格式规范（PKL & CSV）

### 5.1 PKL 字典结构
由 `bvh_to_pkl.py` / `smplx_to_robot.py` / `gvhmr_to_robot.py` 导出：

| 字段名 | 类型 / 形状 | 单位 / 约定 |
| --- | --- | --- |
| `fps` | `float` 或 `int` | 帧率（Hz）。`smplx_to_robot.py` / `gvhmr_to_robot.py` 默认 `tgt_fps = 30`；`bvh_to_pkl.py` 可通过 `--motion_fps` 指定（常用 `50` Hz）。 |
| `root_pos` | `np.ndarray`, `(T, 3)` | 世界坐标系基座三维位置 `[x, y, z]`（米，Z-up）。 |
| `root_rot` | `np.ndarray`, `(T, 4)` | **基座四元数，顺序为 `xyzw`（标量在后）**。注意：MuJoCo 内部 `qpos[3:7]` 为 `wxyz`，保存 PKL 时通过 `qpos[3:7][[1, 2, 3, 0]]` 转换为 `xyzw`；回放时再转回 `wxyz`。 |
| `dof_pos` | `np.ndarray`, `(T, N_dof)` | 关节角度（弧度 `rad`）。 |
| `robot` / `dof_layout` | 可选（`bvh_to_pkl.py` 写入） | 记录机型名与 `leg_indices`/`waist_indices`/`arm_indices`。 |
| `local_body_pos` / `link_body_list` | `None` | 当前脚本默认置 `None`（未导出连杆局部坐标）。 |

### 5.2 CSV 格式（无表头）
每行对应 1 帧，列内容为：`[root_pos(3), root_rot_xyzw(4), dof_pos(N_dof)]`：
- `roban_s14` / `roban_s17`: `3 + 4 + 21 = 28` 列
- `kuavo_s52` / `kuavo_s54`: `3 + 4 + 27 = 34` 列（不含头部 2 关节）
- `aelos`: `3 + 4 + 16 = 23` 列

### 5.3 GVHMR 直接对接接口（`general_motion_retargeting/utils/smpl.py`）
`load_gvhmr_pred_file()` 直接读取 GVHMR 输出的 `hmr4d_results.pt` 中的 `smpl_params_global`：
- `body_pose` `(T, 63)`、`global_orient` `(T, 3)`、`transl` `(T, 3)`、`betas`（由 10 维 zero-pad 至 16 维适配 SMPL-X），默认帧率设为 `30` Hz。
- `get_gvhmr_data_offline_fast()` 通过绕 X 轴旋转矩阵 `[[1, 0, 0], [0, 0, -1], [0, 1, 0]]` 将 GVHMR 的 Y-up 世界坐标系转换至 MuJoCo 的 Z-up 世界坐标系。

## 6. 环境依赖（`setup.py`）
Python `>= 3.10`，核心依赖包括 `mujoco`、`mink`、`qpsolvers[proxqp]`、`numpy`、`scipy`、`smplx`、`loop_rate_limiters`、`opencv-python`、`imageio[ffmpeg]`、`rich` 和 `tqdm`。

若使用 `smplx_to_robot.py` / `gvhmr_to_robot.py`，需自行从官网注册下载 `SMPLX_{NEUTRAL,FEMALE,MALE}.npz` 放入 `assets/body_models/smplx/`。
