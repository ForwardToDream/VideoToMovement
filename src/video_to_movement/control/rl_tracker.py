"""Universal ONNX whole-body RL motion tracking controller (SuperMimic GenCoord contract)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from video_to_movement.common import RobotTrajectoryData, quat_wxyz_to_xyzw, require_joint_order

from .config import ControlConfig
from .pd import JointPDController


@dataclass(frozen=True)
class RLPolicyMeta:
    """Contract metadata accompanying an exported universal SuperMimic ONNX policy."""

    robot: str
    joint_names: list[str]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    kp_xml: np.ndarray
    kd_xml: np.ndarray
    torque_limits_xml: np.ndarray
    control_freq_hz: float
    sim_dt: float
    actor_obs: str
    history_length: int
    obs_dim: int
    goal_dim: int
    num_goal_frames: int
    goal_frame_stride: int
    action_dim: int

    @classmethod
    def from_json(cls, path: str | Path) -> RLPolicyMeta:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format") != "supermimic_gencoord_universal":
            raise ValueError(f"Unsupported RL policy format in {path}: {raw.get('format')}")
        return cls(
            robot=str(raw["robot"]),
            joint_names=[str(n) for n in raw["joint_names"]],
            default_joint_pos=np.asarray(raw["default_joint_pos"], dtype=np.float64),
            action_scale=np.asarray(raw["action_scale"], dtype=np.float64),
            kp_xml=np.asarray(raw["kp_xml"], dtype=np.float64),
            kd_xml=np.asarray(raw["kd_xml"], dtype=np.float64),
            torque_limits_xml=np.asarray(raw["torque_limits_xml"], dtype=np.float64),
            control_freq_hz=float(raw["control_freq_hz"]),
            sim_dt=float(raw["sim_dt"]),
            actor_obs=str(raw["actor_obs"]),
            history_length=int(raw["history_length"]),
            obs_dim=int(raw["obs_dim"]),
            goal_dim=int(raw["goal_dim"]),
            num_goal_frames=int(raw["num_goal_frames"]),
            goal_frame_stride=int(raw["goal_frame_stride"]),
            action_dim=int(raw["action_dim"]),
        )


def _quat_wxyz_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    q = q / norm
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _resolve_meta_path(onnx_path: Path, meta_path: str | Path | None = None) -> Path:
    if meta_path is not None:
        return Path(meta_path)
    candidates = (
        onnx_path.with_name(f"{onnx_path.stem}_meta.json"),
        onnx_path.with_suffix(".meta.json"),
        onnx_path.parent / "policy_meta.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Missing RL policy metadata JSON alongside {onnx_path} "
        f"(checked {', '.join(c.name for c in candidates)})"
    )


class RLMotionTrackingController:
    """Closed-loop 50 Hz ONNX motion-tracking policy backed by a 500 Hz JointPDController."""

    def __init__(
        self,
        onnx_path: str | Path,
        meta: RLPolicyMeta,
        pd_controller: JointPDController,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.meta = meta
        self.pd = pd_controller
        if meta.actor_obs not in {"proprio", "rep_state"}:
            raise ValueError(f"Unsupported actor_obs mode: {meta.actor_obs}")
        if meta.history_length < 1:
            raise ValueError(f"history_length must be >= 1, got {meta.history_length}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        self._ref_dof_pos: np.ndarray | None = None
        self._ref_dof_vel: np.ndarray | None = None
        self._ref_root_mats: np.ndarray | None = None
        self._last_action = np.zeros(meta.action_dim, dtype=np.float64)
        self._q_des = meta.default_joint_pos.copy()
        self._history: np.ndarray | None = None

    @classmethod
    def from_checkpoint(
        cls,
        onnx_path: str | Path,
        control_config: ControlConfig,
        meta_path: str | Path | None = None,
    ) -> RLMotionTrackingController:
        """Load an exported ONNX policy + metadata and align inner-loop PD gains."""
        ckpt = Path(onnx_path)
        meta = RLPolicyMeta.from_json(_resolve_meta_path(ckpt, meta_path))
        if meta.robot != control_config.robot:
            raise ValueError(
                f"RL policy robot '{meta.robot}' does not match control config '{control_config.robot}'"
            )
        if meta.action_dim != len(control_config.xml_to_actuator_indices):
            raise ValueError(
                f"RL policy action_dim {meta.action_dim} != control DoF {len(control_config.xml_to_actuator_indices)}"
            )
        if not np.isclose(meta.sim_dt, control_config.sim_dt, rtol=1e-3, atol=1e-6):
            raise ValueError(
                f"RL policy sim_dt ({meta.sim_dt}) does not match control_config.sim_dt ({control_config.sim_dt})"
            )
        # Match MuJoCo BuiltinPositionActuator semantics: kp/kd/torque limits without extra q_des clipping.
        pd_ctrl = JointPDController(
            kp_xml=meta.kp_xml,
            kd_xml=meta.kd_xml,
            torque_limits_xml=meta.torque_limits_xml,
            xml_to_actuator_indices=control_config.xml_to_actuator_indices,
            pos_min_xml=control_config.pos_min_xml,
            pos_max_xml=control_config.pos_max_xml,
            soft_limit_margin_rad=control_config.soft_limit_margin_rad,
            enable_torque_clip=control_config.enable_torque_clip,
            enable_joint_soft_limit=False,
        )
        return cls(onnx_path=ckpt, meta=meta, pd_controller=pd_ctrl)

    @property
    def control_freq_hz(self) -> float:
        return self.meta.control_freq_hz

    @property
    def last_action(self) -> np.ndarray:
        """Return a copy of the most recent raw 50 Hz policy action in XML joint order."""
        return self._last_action.copy()

    def reset(self, traj: RobotTrajectoryData) -> None:
        """Bind a reference RobotTrajectoryData and reset policy state/history."""
        require_joint_order(traj, self.meta.joint_names)
        if not np.isclose(traj.fps, self.meta.control_freq_hz, rtol=1e-3, atol=1e-3):
            raise ValueError(
                f"Reference trajectory fps ({traj.fps}) must match RL policy control_freq_hz "
                f"({self.meta.control_freq_hz})"
            )
        t_len = int(traj.dof_pos.shape[0])
        if t_len < 1:
            raise ValueError("Reference trajectory must have at least one frame")
        self._ref_dof_pos = np.asarray(traj.dof_pos, dtype=np.float64)
        if traj.dof_vel is not None:
            self._ref_dof_vel = np.asarray(traj.dof_vel, dtype=np.float64)
        elif t_len > 1:
            self._ref_dof_vel = np.gradient(self._ref_dof_pos, 1.0 / float(traj.fps), axis=0)
        else:
            self._ref_dof_vel = np.zeros_like(self._ref_dof_pos)

        rr_xyzw = (
            traj.root_rot
            if traj.quat_order == "xyzw"
            else quat_wxyz_to_xyzw(traj.root_rot)
        )
        norms = np.linalg.norm(rr_xyzw, axis=-1, keepdims=True)
        rr_xyzw = rr_xyzw / np.maximum(norms, 1e-12)
        self._ref_root_mats = Rotation.from_quat(rr_xyzw).as_matrix()

        self._last_action = np.zeros(self.meta.action_dim, dtype=np.float64)
        self._q_des = self._ref_dof_pos[0].copy()
        self._history = None

    def _build_sensor(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        r_root = _quat_wxyz_to_matrix(qpos[3:7])
        g_b = r_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        w_b = np.asarray(qvel[3:6], dtype=np.float64)
        qj = np.asarray(qpos[7 : 7 + self.meta.action_dim], dtype=np.float64)
        vj = np.asarray(qvel[6 : 6 + self.meta.action_dim], dtype=np.float64)
        if self.meta.actor_obs == "proprio":
            return np.concatenate(
                (g_b, w_b, qj - self.meta.default_joint_pos, vj, self._last_action)
            )
        v_b = r_root.T @ np.asarray(qvel[0:3], dtype=np.float64)
        return np.concatenate((qpos[2:3], g_b, v_b, w_b, qj, vj, self._last_action))

    def _build_goal(self, qpos: np.ndarray, frame_idx: int) -> np.ndarray:
        if self._ref_dof_pos is None or self._ref_dof_vel is None or self._ref_root_mats is None:
            raise RuntimeError("Call reset(traj) before running RLMotionTrackingController")
        t_len = self._ref_dof_pos.shape[0]
        idx = np.minimum(
            max(int(frame_idx), 0)
            + np.arange(self.meta.num_goal_frames) * self.meta.goal_frame_stride,
            t_len - 1,
        )
        content = np.concatenate(
            (self._ref_dof_pos[idx], self._ref_dof_vel[idx]), axis=-1
        ).reshape(-1)
        r_root_t = _quat_wxyz_to_matrix(qpos[3:7]).T
        rel_mats = np.einsum("ij,njk->nik", r_root_t, self._ref_root_mats[idx])
        rel_ori_rot6d = rel_mats[:, :, :2].reshape(-1)
        return np.concatenate((content, rel_ori_rot6d))

    def compute_action(self, qpos: np.ndarray, qvel: np.ndarray, frame_idx: int) -> np.ndarray:
        """Run one 50 Hz ONNX policy step and return raw actions in XML joint order."""
        sensor = self._build_sensor(qpos, qvel)
        if self._history is None:
            self._history = np.repeat(sensor[None, :], self.meta.history_length, axis=0)
        elif self.meta.history_length > 1:
            self._history[:-1] = self._history[1:]
            self._history[-1] = sensor
        else:
            self._history[0] = sensor

        goal = self._build_goal(qpos, frame_idx)
        obs = np.concatenate((self._history.reshape(-1), goal))[None, :].astype(np.float32)
        action = np.asarray(
            self._session.run([self._output_name], {self._input_name: obs})[0][0],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(action)):
            raise FloatingPointError("RL policy produced non-finite action")
        self._last_action = action
        return action

    def compute_torques_from_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        frame_idx: int,
        update_policy: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update 50 Hz target if requested and compute 500 Hz PD torques (actuator order)."""
        if update_policy:
            action = self.compute_action(qpos, qvel, frame_idx)
            self._q_des = self.meta.default_joint_pos + self.meta.action_scale * action
        n = self.meta.action_dim
        return self.pd.compute_torques(
            qpos[7 : 7 + n],
            qvel[6 : 6 + n],
            self._q_des,
            qd_des_xml=None,
        )
