"""Config-driven OpenLET SONIC 5-input ONNX whole-body motion tracker and CSV I/O.

Robot-agnostic implementation of the OpenLET LejuLab-Deploy SONIC contract:
all joint orders, direction signs, PD gains, default poses, IMU/torso frames,
sole geometry, and ramp parameters are supplied via ControlConfig (YAML).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from video_to_movement.common import (
    RobotTrajectoryData,
    quat_xyzw_to_wxyz,
    require_joint_order,
)

from .config import ControlConfig
from .pd import JointPDController


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_norm_wxyz(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_norm_wxyz(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _yaw_from_quat_wxyz(q: np.ndarray) -> float:
    w, x, y, z = _quat_norm_wxyz(q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _relative_yaw_wxyz(q_robot: np.ndarray, q_ref: np.ndarray) -> float:
    q_rel = _quat_norm_wxyz(
        _quat_mul_wxyz(_quat_norm_wxyz(q_robot), _quat_conj_wxyz(_quat_norm_wxyz(q_ref)))
    )
    return _yaw_from_quat_wxyz(q_rel)


def _quat_from_yaw_wxyz(yaw: float) -> np.ndarray:
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def _rot_inv_vec_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _quat_to_rotmat_wxyz(q).T @ v


def sonic_csv_header(n_dof: int) -> List[str]:
    """Column headers for OpenLET SONIC 50 Hz CSV (49 columns when n_dof == 21)."""
    return (
        [
            "body_pos_x",
            "body_pos_y",
            "body_pos_z",
            "body_quat_w",
            "body_quat_x",
            "body_quat_y",
            "body_quat_z",
        ]
        + [f"joint_pos{i:02d}" for i in range(n_dof)]
        + [f"joint_vel_{i:02d}" for i in range(n_dof)]
    )


@dataclass(frozen=True)
class SonicPolicyMeta:
    """Contract metadata exposed by SonicMotionTrackingController."""

    robot: str
    joint_names: List[str]
    policy_joint_order: List[str]
    control_freq_hz: float
    sim_dt: float
    actor_obs: str
    history_length: int
    future_steps: Tuple[int, ...]
    action_dim: int


@dataclass
class SonicMotionClip:
    """50 Hz SONIC motion reference in policy-space joint order."""

    body_pos: np.ndarray  # (T, 3) IMU/torso anchor world position
    body_quat: np.ndarray  # (T, 4) IMU/torso anchor world quat [w, x, y, z]
    joint_pos: np.ndarray  # (T, N_dof) policy-space joint positions
    joint_vel: np.ndarray  # (T, N_dof) policy-space joint velocities
    fps: float = 50.0
    name: str = "motion"

    @property
    def num_frames(self) -> int:
        return int(self.body_pos.shape[0])

    @property
    def num_dof(self) -> int:
        return int(self.joint_pos.shape[1])

    def body_lin_vel_at(self, frame: int, dt: float) -> np.ndarray:
        """Exact mirror of OpenLET MotionTrajectory::getBodyLinVelAtOffset."""
        t_len = self.num_frames
        if t_len <= 1 or dt <= 0.0:
            return np.zeros(3, dtype=np.float64)
        f = int(np.clip(frame, 0, t_len - 1))
        if f == 0:
            return (self.body_pos[1] - self.body_pos[0]) / dt
        if f == t_len - 1:
            return (self.body_pos[f] - self.body_pos[f - 1]) / dt
        return (self.body_pos[f + 1] - self.body_pos[f - 1]) / (2.0 * dt)

    def body_ang_vel_at(self, frame: int, dt: float) -> np.ndarray:
        """Exact mirror of OpenLET getRefBaseVel body-frame angular velocity."""
        t_len = self.num_frames
        if t_len <= 1 or dt <= 0.0:
            return np.zeros(3, dtype=np.float64)
        f0 = int(np.clip(frame, 0, t_len - 1))
        f1 = int(np.clip(frame + 1, 0, t_len - 1))
        if f0 == f1:
            return np.zeros(3, dtype=np.float64)
        q0 = _quat_norm_wxyz(self.body_quat[f0])
        q1 = _quat_norm_wxyz(self.body_quat[f1])
        delta = _quat_norm_wxyz(_quat_mul_wxyz(_quat_conj_wxyz(q0), q1))
        if delta[0] < 0.0:
            delta = -delta
        return (2.0 / dt) * delta[1:4]


def load_sonic_csv(csv_path: Path | str, fps: float = 50.0) -> SonicMotionClip:
    """Load an OpenLET SONIC CSV (comma or tab delimited)."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8") as f:
        header = f.readline()
        sep = "\t" if "\t" in header else ","
        rows: List[List[float]] = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [float(x) for x in line.split(sep) if x != ""]
            if vals:
                rows.append(vals)
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 9 or (arr.shape[1] - 7) % 2 != 0:
        raise ValueError(f"Expected (T, 7 + 2*N_dof) in {path}, got {arr.shape}")
    n_dof = (arr.shape[1] - 7) // 2
    return SonicMotionClip(
        body_pos=arr[:, 0:3].copy(),
        body_quat=arr[:, 3:7].copy(),
        joint_pos=arr[:, 7 : 7 + n_dof].copy(),
        joint_vel=arr[:, 7 + n_dof : 7 + 2 * n_dof].copy(),
        fps=float(fps),
        name=path.stem,
    )


def save_sonic_csv(
    clip: SonicMotionClip,
    out_csv: Path | str,
    delimiter: str = ",",
) -> Path:
    """Write a real-robot-deployable OpenLET SONIC CSV (Manual Appendix A)."""
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.concatenate(
        [clip.body_pos, clip.body_quat, clip.joint_pos, clip.joint_vel],
        axis=1,
    )
    header = sonic_csv_header(clip.num_dof)
    with path.open("w", encoding="utf-8") as f:
        f.write(delimiter.join(header) + "\n")
        for row in arr:
            f.write(delimiter.join(f"{v:.8f}" for v in row) + "\n")
    return path


def _resolve_joint_mappings(
    ctrl_cfg: ControlConfig,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (xml_names, policy_names, xml_to_pol_idx, pol_to_xml_idx, joint_dir_pol, default_pos_pol)."""
    sonic = ctrl_cfg.rl_tracker.sonic
    xml_names = list(ctrl_cfg.joint_names_xml)
    if not xml_names:
        raise ValueError("ControlConfig.joint_names_xml is required for SONIC controller")
    pol_names = list(sonic.policy_joint_order) if sonic.policy_joint_order else list(xml_names)
    if set(pol_names) != set(xml_names) or len(pol_names) != len(xml_names):
        raise ValueError(
            "sonic.policy_joint_order must be a permutation of robot joint_orders.xml_order"
        )
    xml_to_pol = np.array([xml_names.index(n) for n in pol_names], dtype=np.int64)
    pol_to_xml = np.array([pol_names.index(n) for n in xml_names], dtype=np.int64)
    joint_dir = np.array(
        [float(sonic.joint_direction_by_joint.get(n, 1.0)) for n in pol_names],
        dtype=np.float64,
    )
    default_pos = np.array(
        [float(sonic.joint_default_pos_by_joint.get(n, 0.0)) for n in pol_names],
        dtype=np.float64,
    )
    return xml_names, pol_names, xml_to_pol, pol_to_xml, joint_dir, default_pos


def _read_anchor_pose(
    model: mj.MjModel,
    data: mj.MjData,
    imu_site_id: int,
    torso_body_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read anchor world position and [w, x, y, z] quaternion from IMU site or torso body."""
    if imu_site_id >= 0:
        pos = data.site_xpos[imu_site_id].copy()
        rot = data.site_xmat[imu_site_id].reshape(3, 3)
        quat = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(quat, rot.ravel())
        return pos, _quat_norm_wxyz(quat)
    if torso_body_id >= 0:
        return data.xpos[torso_body_id].copy(), _quat_norm_wxyz(data.xquat[torso_body_id].copy())
    return data.qpos[0:3].copy(), _quat_norm_wxyz(data.qpos[3:7].copy())


def _compute_standing_anchor_z(
    model: mj.MjModel,
    data: mj.MjData,
    ctrl_cfg: ControlConfig,
    q_stand_xml: np.ndarray,
    yaw: float,
    imu_site_id: int,
    torso_body_id: int,
    sole_clearance_m: float,
) -> float:
    """Compute exact IMU/torso anchor Z so the lowest configured foot sole point rests at sole_clearance_m."""
    n_dof = len(q_stand_xml)
    kin_geo = ctrl_cfg.kinodynamic_geometry
    z_guess = float(kin_geo.nominal_pelvis_height_m) if kin_geo is not None else 0.77
    q_base = _quat_from_yaw_wxyz(yaw)

    mj.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, z_guess]
    data.qpos[3:7] = q_base
    data.qpos[7 : 7 + n_dof] = q_stand_xml
    mj.mj_fwdPosition(model, data)

    anchor_z_before, _ = _read_anchor_pose(model, data, imu_site_id, torso_body_id)
    if kin_geo is not None:
        corners = np.asarray(kin_geo.sole_corners_local_m, dtype=np.float64)
        center = np.array(
            [kin_geo.sole_center_local_m[0], kin_geo.sole_center_local_m[1], kin_geo.sole_bottom_z_local_m],
            dtype=np.float64,
        )
        pts_local = np.vstack([corners, center[None, :]])
        min_z = 1e9
        for bname in kin_geo.foot_bodies:
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                pts_w = data.xpos[bid][None, :] + (data.xmat[bid].reshape(3, 3) @ pts_local.T).T
                min_z = min(min_z, float(pts_w[:, 2].min()))
        if min_z < 1e8:
            return float(anchor_z_before[2] + (sole_clearance_m - min_z))

    floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        dists = [
            float(mj.mj_geomDistance(model, data, floor_id, g, 2.0, None))
            for g in range(model.ngeom)
            if g != floor_id and (model.geom_contype[g] > 0 or model.geom_conaffinity[g] > 0)
        ]
        if dists:
            return float(anchor_z_before[2] + (sole_clearance_m - min(dists)))
    return float(anchor_z_before[2])


def build_sonic_motion_clip(
    traj: RobotTrajectoryData,
    control_config: ControlConfig,
    *,
    name: str = "motion",
    add_standing_ramps: bool | None = None,
) -> SonicMotionClip:
    """Convert RobotTrajectoryData (XML order) into a robot-agnostic SonicMotionClip via MuJoCo FK."""
    xml_names, _, xml_to_pol, _, joint_dir, _ = _resolve_joint_mappings(control_config)
    require_joint_order(traj, xml_names)
    sonic = control_config.rl_tracker.sonic

    fps = float(traj.fps)
    dt = 1.0 / fps
    t_len = int(traj.dof_pos.shape[0])
    n_dof = len(xml_names)

    model = mj.MjModel.from_xml_path(str(control_config.mjcf_xml))
    data = mj.MjData(model)
    imu_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, sonic.imu_site)
    torso_body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, sonic.torso_body)

    root_pos = np.asarray(traj.root_pos, dtype=np.float64)
    rr_wxyz = (
        quat_xyzw_to_wxyz(traj.root_rot) if traj.quat_order == "xyzw" else np.asarray(traj.root_rot, dtype=np.float64)
    )
    rr_wxyz = rr_wxyz / np.maximum(np.linalg.norm(rr_wxyz, axis=1, keepdims=True), 1e-12)
    dof_xml = np.asarray(traj.dof_pos, dtype=np.float64)

    body_pos = np.zeros((t_len, 3), dtype=np.float64)
    body_quat = np.zeros((t_len, 4), dtype=np.float64)
    for t in range(t_len):
        data.qpos[:] = 0.0
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = rr_wxyz[t]
        data.qpos[7 : 7 + n_dof] = dof_xml[t]
        mj.mj_fwdPosition(model, data)
        body_pos[t], body_quat[t] = _read_anchor_pose(model, data, imu_site_id, torso_body_id)

    for t in range(1, t_len):
        if np.dot(body_quat[t], body_quat[t - 1]) < 0.0:
            body_quat[t] *= -1.0

    q_pol = dof_xml[:, xml_to_pol] * joint_dir[None, :]
    qd_pol = np.gradient(q_pol, dt, axis=0) if t_len > 1 else np.zeros_like(q_pol)
    clip = SonicMotionClip(
        body_pos=body_pos,
        body_quat=body_quat,
        joint_pos=q_pol,
        joint_vel=qd_pol,
        fps=fps,
        name=name,
    )
    use_ramps = sonic.standing_ramps.enabled if add_standing_ramps is None else bool(add_standing_ramps)
    if use_ramps and t_len >= 1:
        return add_standing_ramps_to_clip(clip, control_config, model=model, data=data)
    return clip


def add_standing_ramps_to_clip(
    clip: SonicMotionClip,
    control_config: ControlConfig,
    *,
    model: mj.MjModel | None = None,
    data: mj.MjData | None = None,
) -> SonicMotionClip:
    """Wrap any SonicMotionClip with smooth cosine standing ramp-in and ramp-out segments."""
    if clip.num_frames < 1:
        return clip
    sonic = control_config.rl_tracker.sonic
    xml_names, _, xml_to_pol, _, joint_dir, _ = _resolve_joint_mappings(control_config)
    if model is None:
        model = mj.MjModel.from_xml_path(str(control_config.mjcf_xml))
    if data is None:
        data = mj.MjData(model)
    imu_site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, sonic.imu_site)
    torso_body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, sonic.torso_body)

    fps = float(clip.fps)
    dt = 1.0 / max(fps, 1.0)
    body_pos = clip.body_pos.copy()
    body_quat = clip.body_quat.copy()
    q_pol = clip.joint_pos.copy()

    q_stand_xml = np.array(
        [float(control_config.default_standing_dof_pos_xml.get(n, 0.0)) for n in xml_names],
        dtype=np.float64,
    )
    stand_q_pol = q_stand_xml[xml_to_pol] * joint_dir

    yaw0 = _yaw_from_quat_wxyz(body_quat[0])
    q_stand_start = _quat_from_yaw_wxyz(yaw0)
    if np.dot(q_stand_start, body_quat[0]) < 0.0:
        q_stand_start = -q_stand_start
    z_stand = _compute_standing_anchor_z(
        model,
        data,
        control_config,
        q_stand_xml,
        yaw0,
        imu_site_id,
        torso_body_id,
        sole_clearance_m=sonic.standing_ramps.sole_clearance_m,
    )
    p_stand_start = np.array([body_pos[0, 0], body_pos[0, 1], z_stand], dtype=np.float64)

    n_hold = max(1, int(round(sonic.standing_ramps.hold_stand_s * fps)))
    n_ramp = max(2, int(round(sonic.standing_ramps.ramp_s * fps)))
    s = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_ramp)))

    pre_pos = np.vstack(
        [
            np.repeat(p_stand_start[None, :], n_hold, axis=0),
            (1.0 - s[:, None]) * p_stand_start[None, :] + s[:, None] * body_pos[0:1],
        ]
    )
    pre_q = np.vstack(
        [
            np.repeat(stand_q_pol[None, :], n_hold, axis=0),
            (1.0 - s[:, None]) * stand_q_pol[None, :] + s[:, None] * q_pol[0:1],
        ]
    )
    r_start = Rotation.from_quat([q_stand_start[1], q_stand_start[2], q_stand_start[3], q_stand_start[0]])
    r_f0 = Rotation.from_quat([body_quat[0, 1], body_quat[0, 2], body_quat[0, 3], body_quat[0, 0]])
    drot_in = (r_start.inv() * r_f0).as_rotvec()
    ramp_in_q = []
    for alpha in s:
        qx, qy, qz, qw = (r_start * Rotation.from_rotvec(alpha * drot_in)).as_quat()
        ramp_in_q.append([qw, qx, qy, qz])
    pre_quat = np.vstack([np.repeat(q_stand_start[None, :], n_hold, axis=0), np.asarray(ramp_in_q)])

    yaw_end = _yaw_from_quat_wxyz(body_quat[-1])
    q_stand_end = _quat_from_yaw_wxyz(yaw_end)
    if np.dot(q_stand_end, body_quat[-1]) < 0.0:
        q_stand_end = -q_stand_end
    p_stand_end = np.array([body_pos[-1, 0], body_pos[-1, 1], z_stand], dtype=np.float64)

    post_pos = np.vstack(
        [
            (1.0 - s[:, None]) * body_pos[-1:] + s[:, None] * p_stand_end[None, :],
            np.repeat(p_stand_end[None, :], n_hold, axis=0),
        ]
    )
    post_q = np.vstack(
        [
            (1.0 - s[:, None]) * q_pol[-1:] + s[:, None] * stand_q_pol[None, :],
            np.repeat(stand_q_pol[None, :], n_hold, axis=0),
        ]
    )
    r_fend = Rotation.from_quat([body_quat[-1, 1], body_quat[-1, 2], body_quat[-1, 3], body_quat[-1, 0]])
    r_end = Rotation.from_quat([q_stand_end[1], q_stand_end[2], q_stand_end[3], q_stand_end[0]])
    drot_out = (r_fend.inv() * r_end).as_rotvec()
    ramp_out_q = []
    for alpha in s:
        qx, qy, qz, qw = (r_fend * Rotation.from_rotvec(alpha * drot_out)).as_quat()
        ramp_out_q.append([qw, qx, qy, qz])
    post_quat = np.vstack([np.asarray(ramp_out_q), np.repeat(q_stand_end[None, :], n_hold, axis=0)])

    body_pos = np.vstack([pre_pos[:-1], body_pos, post_pos[1:]])
    body_quat = np.vstack([pre_quat[:-1], body_quat, post_quat[1:]])
    q_pol = np.vstack([pre_q[:-1], q_pol, post_q[1:]])

    t_all = body_pos.shape[0]
    for t in range(1, t_all):
        if np.dot(body_quat[t], body_quat[t - 1]) < 0.0:
            body_quat[t] *= -1.0

    qd_pol = np.gradient(q_pol, dt, axis=0) if t_all > 1 else np.zeros_like(q_pol)
    if t_all > 1:
        qd_pol[0] = 0.0
        qd_pol[-1] = 0.0

    return SonicMotionClip(
        body_pos=body_pos,
        body_quat=body_quat,
        joint_pos=q_pol,
        joint_vel=qd_pol,
        fps=fps,
        name=clip.name,
    )


class SonicMotionTrackingController:
    """Closed-loop 50 Hz OpenLET SONIC 5-input ONNX policy backed by a 1000 Hz JointPDController."""

    _TERM_NAMES = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions")

    def __init__(
        self,
        onnx_path: str | Path,
        control_config: ControlConfig,
        pd_controller: JointPDController,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.control_config = control_config
        self.sonic_cfg = control_config.rl_tracker.sonic
        self.pd = pd_controller

        (
            self._xml_names,
            self._pol_names,
            self._xml_to_pol,
            self._pol_to_xml,
            self._joint_dir_pol,
            self._default_pos_pol,
        ) = _resolve_joint_mappings(control_config)
        self._n_dof = len(self._xml_names)
        self._action_scale = float(self.sonic_cfg.action_scale)
        self._history_length = int(self.sonic_cfg.history_length)
        self._future_steps = tuple(int(k) for k in self.sonic_cfg.future_steps)
        self._boot_max = max(float(self.sonic_cfg.boot_max), 1e-6)
        self._fixed_reference_yaw = bool(self.sonic_cfg.fixed_reference_yaw)
        self._control_freq_hz = float(control_config.rl_tracker.control_freq_hz)
        self._policy_dt = 1.0 / self._control_freq_hz

        self.meta = SonicPolicyMeta(
            robot=control_config.robot,
            joint_names=list(self._xml_names),
            policy_joint_order=list(self._pol_names),
            control_freq_hz=self._control_freq_hz,
            sim_dt=float(control_config.sim_dt),
            actor_obs="openlet_sonic_5input",
            history_length=self._history_length,
            future_steps=self._future_steps,
            action_dim=self._n_dof,
        )

        # Lightweight MuJoCo kinematics handle for exact robot-agnostic IMU pose & gyro reading
        self._kin_model = mj.MjModel.from_xml_path(str(control_config.mjcf_xml))
        self._kin_data = mj.MjData(self._kin_model)
        self._imu_site_id = mj.mj_name2id(
            self._kin_model, mj.mjtObj.mjOBJ_SITE, self.sonic_cfg.imu_site
        )
        self._torso_body_id = mj.mj_name2id(
            self._kin_model, mj.mjtObj.mjOBJ_BODY, self.sonic_cfg.torso_body
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._output_name = self._session.get_outputs()[0].name

        self._clip: SonicMotionClip | None = None
        self._term_stacks: Dict[str, deque] = {}
        self._history_initialized = False
        self._last_action_pol = np.zeros(self._n_dof, dtype=np.float64)
        self._q_des_xml = np.zeros(self._n_dof, dtype=np.float64)
        self._ref_yaw_offset: float | None = None
        self._step_count = 0

    @classmethod
    def from_checkpoint(
        cls,
        onnx_path: str | Path,
        control_config: ControlConfig,
    ) -> SonicMotionTrackingController:
        """Load an OpenLET SONIC ONNX policy and build its inner-loop JointPDController."""
        ckpt = Path(onnx_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"SONIC ONNX checkpoint not found: {ckpt}")
        pd_ctrl = JointPDController(
            kp_xml=control_config.kp_xml,
            kd_xml=control_config.kd_xml,
            torque_limits_xml=control_config.torque_limits_xml,
            xml_to_actuator_indices=control_config.xml_to_actuator_indices,
            pos_min_xml=control_config.pos_min_xml,
            pos_max_xml=control_config.pos_max_xml,
            soft_limit_margin_rad=control_config.soft_limit_margin_rad,
            enable_torque_clip=control_config.enable_torque_clip,
            enable_joint_soft_limit=False,
        )
        return cls(onnx_path=ckpt, control_config=control_config, pd_controller=pd_ctrl)

    @property
    def control_freq_hz(self) -> float:
        return self._control_freq_hz

    @property
    def last_action(self) -> np.ndarray:
        """Return a copy of the most recent raw 50 Hz policy action in XML joint order."""
        return self._last_action_pol[self._pol_to_xml].copy()

    def reset_clip(self, clip: SonicMotionClip) -> None:
        """Bind a SonicMotionClip directly and reset policy history and yaw alignment."""
        if clip.num_frames < 1:
            raise ValueError("SonicMotionClip must contain at least one frame")
        if clip.num_dof != self._n_dof:
            raise ValueError(f"SonicMotionClip DoF {clip.num_dof} != controller DoF {self._n_dof}")
        if not np.isclose(clip.fps, self._control_freq_hz, rtol=1e-3, atol=1e-3):
            raise ValueError(
                f"Reference clip fps ({clip.fps}) must match SONIC control_freq_hz ({self._control_freq_hz})"
            )
        self._clip = clip
        self._term_stacks = {
            k: deque(maxlen=self._history_length) for k in self._TERM_NAMES
        }
        self._history_initialized = False
        self._last_action_pol = np.zeros(self._n_dof, dtype=np.float64)
        q0_sim_pol = self._joint_dir_pol * clip.joint_pos[0]
        self._q_des_xml = q0_sim_pol[self._pol_to_xml].copy()
        self._ref_yaw_offset = None
        self._step_count = 0

    def reset(self, traj: RobotTrajectoryData) -> None:
        """Bind a RobotTrajectoryData (exact un-ramped frame alignment) and reset policy state."""
        clip = build_sonic_motion_clip(
            traj,
            self.control_config,
            name=traj.robot_name,
            add_standing_ramps=False,
        )
        self.reset_clip(clip)

    def _read_imu_state(self, qpos: np.ndarray, qvel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact IMU world quat [w,x,y,z] and local angular velocity via MuJoCo FK."""
        self._kin_data.qpos[:] = qpos
        self._kin_data.qvel[:] = qvel
        mj.mj_fwdPosition(self._kin_model, self._kin_data)
        mj.mj_fwdVelocity(self._kin_model, self._kin_data)

        _, imu_quat = _read_anchor_pose(
            self._kin_model, self._kin_data, self._imu_site_id, self._torso_body_id
        )
        vel6 = np.zeros(6, dtype=np.float64)
        if self._imu_site_id >= 0:
            mj.mj_objectVelocity(
                self._kin_model,
                self._kin_data,
                mj.mjtObj.mjOBJ_SITE,
                self._imu_site_id,
                vel6,
                1,
            )
            gyro = vel6[:3].copy()
        elif self._torso_body_id >= 0:
            mj.mj_objectVelocity(
                self._kin_model,
                self._kin_data,
                mj.mjtObj.mjOBJ_BODY,
                self._torso_body_id,
                vel6,
                1,
            )
            gyro = vel6[:3].copy()
        else:
            gyro = np.asarray(qvel[3:6], dtype=np.float64).copy()
        return imu_quat, gyro

    def compute_action(self, qpos: np.ndarray, qvel: np.ndarray, frame_idx: int) -> np.ndarray:
        """Run one 50 Hz SONIC ONNX inference step and return policy-space actions."""
        if self._clip is None:
            raise RuntimeError("Call reset(traj) or reset_clip(clip) before compute_action")
        clip = self._clip
        t_len = clip.num_frames
        t = int(np.clip(frame_idx, 0, t_len - 1))

        imu_quat, imu_gyro = self._read_imu_state(qpos, qvel)
        if self._ref_yaw_offset is None:
            self._ref_yaw_offset = _relative_yaw_wxyz(imu_quat, clip.body_quat[t])

        q_sim_pol = np.asarray(qpos[7 : 7 + self._n_dof], dtype=np.float64)[self._xml_to_pol]
        v_sim_pol = np.asarray(qvel[6 : 6 + self._n_dof], dtype=np.float64)[self._xml_to_pol]
        q_pol = self._joint_dir_pol * q_sim_pol
        v_pol = self._joint_dir_pol * v_sim_pol

        proj_grav = _rot_inv_vec_wxyz(imu_quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))
        curr_terms = {
            "projected_gravity": proj_grav,
            "base_ang_vel": imu_gyro,
            "joint_pos": q_pol - self._default_pos_pol,
            "joint_vel": v_pol,
            "actions": self._last_action_pol.copy(),
        }
        if not self._history_initialized:
            for k in self._TERM_NAMES:
                for _ in range(self._history_length):
                    self._term_stacks[k].append(curr_terms[k].copy())
            self._history_initialized = True
        else:
            for k in self._TERM_NAMES:
                self._term_stacks[k].append(curr_terms[k].copy())

        prop = np.concatenate(
            [h_val for k in self._TERM_NAMES for h_val in self._term_stacks[k]],
            axis=0,
        ).astype(np.float32)[None, :]

        boot_val = max(self._boot_max - float(self._step_count), 0.0) / self._boot_max
        boot = np.array([[boot_val]], dtype=np.float32)

        if self._fixed_reference_yaw:
            yaw_align = _quat_from_yaw_wxyz(float(self._ref_yaw_offset))
        else:
            yaw_align = _quat_from_yaw_wxyz(
                _yaw_from_quat_wxyz(imu_quat) - _yaw_from_quat_wxyz(clip.body_quat[t])
            )
        imu_quat_inv = _quat_conj_wxyz(imu_quat)

        te_list: List[np.ndarray] = []
        fc_list: List[np.ndarray] = []
        rv_list: List[np.ndarray] = []
        az_list: List[float] = []
        ori_list: List[np.ndarray] = []
        zero_vel = np.zeros(self._n_dof, dtype=np.float64)

        for k in self._future_steps:
            fk = min(t + k, t_len - 1)
            q_ref_k = clip.joint_pos[fk]
            v_ref_k = zero_vel if fk == t_len - 1 else clip.joint_vel[fk]

            te_list.append(q_ref_k - q_pol)
            fc_list.append(q_ref_k)
            fc_list.append(v_ref_k)

            lin_v = clip.body_lin_vel_at(t + k, self._policy_dt)
            ang_v = clip.body_ang_vel_at(t + k, self._policy_dt)
            rv_list.append(np.concatenate([lin_v, ang_v]))
            az_list.append(float(clip.body_pos[fk, 2]))

            q_tgt_k = _quat_norm_wxyz(_quat_mul_wxyz(yaw_align, _quat_norm_wxyz(clip.body_quat[fk])))
            q_rel = _quat_norm_wxyz(_quat_mul_wxyz(imu_quat_inv, q_tgt_k))
            rot_rel = _quat_to_rotmat_wxyz(q_rel)
            ori_list.append(
                np.array(
                    [
                        rot_rel[0, 0],
                        rot_rel[0, 1],
                        rot_rel[1, 0],
                        rot_rel[1, 1],
                        rot_rel[2, 0],
                        rot_rel[2, 1],
                    ],
                    dtype=np.float64,
                )
            )

        tracking_error = np.concatenate(te_list, axis=0).astype(np.float32)[None, :]
        target = np.concatenate(
            [
                np.concatenate(fc_list, axis=0),
                np.concatenate(rv_list, axis=0),
                np.asarray(az_list, dtype=np.float64),
            ],
            axis=0,
        ).astype(np.float32)[None, :]
        rbt_cmd_mf = np.concatenate(ori_list, axis=0).astype(np.float32)[None, :]

        out = self._session.run(
            [self._output_name],
            {
                "prop": prop,
                "boot": boot,
                "tracking_error": tracking_error,
                "target": target,
                "rbt_cmd_mf": rbt_cmd_mf,
            },
        )[0]
        action_pol = np.asarray(out[0], dtype=np.float64)
        if not np.all(np.isfinite(action_pol)):
            raise FloatingPointError("SONIC policy produced non-finite action")

        self._last_action_pol = action_pol
        self._step_count += 1
        return action_pol

    def compute_torques_from_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        frame_idx: int,
        update_policy: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update 50 Hz SONIC target if requested and compute 1000 Hz PD torques (actuator order)."""
        if update_policy:
            action_pol = self.compute_action(qpos, qvel, frame_idx)
            q_target_sim_pol = self._joint_dir_pol * (
                self._default_pos_pol + action_pol * self._action_scale
            )
            self._q_des_xml = q_target_sim_pol[self._pol_to_xml]
        return self.pd.compute_torques(
            qpos[7 : 7 + self._n_dof],
            qvel[6 : 6 + self._n_dof],
            self._q_des_xml,
            qd_des_xml=None,
        )
