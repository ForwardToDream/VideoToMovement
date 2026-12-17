"""Real-time OpenLET SONIC reference ring buffer and streaming 50 Hz ONNX controller.

Mirrors OpenLET ``LiveSonicReferenceProvider`` resampling semantics (time-indexed ring buffer,
``cursor_delay_s`` resampling, SLERP sign continuity, ``fresh_timeout_s`` / ``hold_timeout_s``
degraded fallback, calibration epoch reset) and reuses ``video_to_movement.control`` contracts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Deque, List, Literal, Sequence, Tuple

import mujoco as mj
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from video_to_movement.control import ControlConfig, JointPDController

ExtrapMode = Literal["clamp", "damped_vel"]


def quat_norm_wxyz(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.asarray(q, dtype=np.float64) / n


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_norm_wxyz(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = quat_norm_wxyz(q0)
    q1 = quat_norm_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_norm_wxyz((1.0 - alpha) * q0 + alpha * q1)
    theta0 = math.acos(min(1.0, max(-1.0, dot)))
    sin0 = math.sin(theta0)
    return quat_norm_wxyz((math.sin((1.0 - alpha) * theta0) / sin0) * q0 + (math.sin(alpha * theta0) / sin0) * q1)


def yaw_from_quat_wxyz(q: np.ndarray) -> float:
    w, x, y, z = quat_norm_wxyz(q)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def relative_yaw_wxyz(q_robot: np.ndarray, q_ref: np.ndarray) -> float:
    q_rel = quat_norm_wxyz(quat_mul_wxyz(quat_norm_wxyz(q_robot), quat_conj_wxyz(quat_norm_wxyz(q_ref))))
    return yaw_from_quat_wxyz(q_rel)


@dataclass
class SonicRefFrame:
    """Single 50 Hz SONIC reference sample in policy joint order."""

    pos: np.ndarray   # (3,) anchor world position
    quat: np.ndarray  # (4,) anchor world quat [w, x, y, z]
    jpos: np.ndarray  # (N_dof,) policy-space joint positions
    jvel: np.ndarray  # (N_dof,) policy-space joint velocities


@dataclass
class LiveBufferConfig:
    """Configuration mirroring OpenLET ``LiveSonicReferenceProvider::Config``."""

    policy_dt: float = 0.02
    cursor_delay_s: float = 0.06
    history_margin_s: float = 0.18
    fresh_timeout_s: float = 0.15
    hold_timeout_s: float = 0.50
    buffer_capacity_s: float = 2.0
    extrapolation_mode: ExtrapMode = "clamp"
    damped_tau_s: float = 0.08
    max_extrap_rot_rad: float = 0.25


class LiveSonicReferenceBuffer:
    """Time-indexed ring buffer implementing OpenLET ``live_reference`` resampling."""

    def __init__(
        self,
        cfg: LiveBufferConfig | None = None,
        *,
        jpos_lo_pol: np.ndarray | None = None,
        jpos_hi_pol: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg or LiveBufferConfig()
        self._jpos_lo = jpos_lo_pol
        self._jpos_hi = jpos_hi_pol
        self._buf: Deque[Tuple[float, SonicRefFrame]] = deque()
        self._calibrated = False
        self._epoch = -1
        self._last_seq = 0
        self._last_fresh_time = -1e9
        self._had_fresh = False
        self._last_window: List[SonicRefFrame] | None = None
        self._last_offsets: Tuple[int, ...] | None = None
        self.accepted_frames = 0
        self.rejected_frames = 0

    def push(
        self,
        recv_time_s: float,
        frame: SonicRefFrame,
        *,
        valid: bool = True,
        calibrated: bool = True,
        epoch: int = 1,
        seq: int | None = None,
    ) -> bool:
        if (
            not valid
            or not np.all(np.isfinite(frame.pos))
            or not np.all(np.isfinite(frame.quat))
            or not np.all(np.isfinite(frame.jpos))
            or not np.all(np.isfinite(frame.jvel))
            or abs(float(np.linalg.norm(frame.quat)) - 1.0) > 1e-2
        ):
            self.rejected_frames += 1
            return False

        if epoch != self._epoch:
            self._buf.clear()
            self._last_seq = 0
            self._epoch = epoch
            self._last_window = None

        self._calibrated = bool(calibrated)
        if seq is not None:
            if self._last_seq != 0 and seq <= self._last_seq:
                self.rejected_frames += 1
                return False
            self._last_seq = int(seq)

        clean = SonicRefFrame(
            pos=np.asarray(frame.pos, dtype=np.float64).copy(),
            quat=quat_norm_wxyz(frame.quat),
            jpos=np.asarray(frame.jpos, dtype=np.float64).copy(),
            jvel=np.asarray(frame.jvel, dtype=np.float64).copy(),
        )
        self._buf.append((float(recv_time_s), clean))
        self.accepted_frames += 1
        while len(self._buf) > 2 and (recv_time_s - self._buf[0][0]) > self.cfg.buffer_capacity_s:
            self._buf.popleft()

        self._last_fresh_time = float(recv_time_s)
        self._had_fresh = True
        return True

    def is_fresh(self, now_s: float) -> bool:
        return bool(self._buf) and (now_s - self._buf[-1][0]) <= self.cfg.fresh_timeout_s

    def ready(self, now_s: float) -> bool:
        if not self._calibrated or len(self._buf) < 2 or not self.is_fresh(now_s):
            return False
        return (self._buf[-1][0] - self._buf[0][0]) >= self.cfg.cursor_delay_s

    def degraded(self, now_s: float) -> bool:
        if not self._had_fresh or self.is_fresh(now_s):
            return False
        return (now_s - self._last_fresh_time) > self.cfg.hold_timeout_s

    def _estimate_newest_body_vel(self) -> Tuple[np.ndarray, np.ndarray]:
        if len(self._buf) < 2:
            return np.zeros(3), np.zeros(3)
        t1, f1 = self._buf[-1]
        idx0 = len(self._buf) - 2
        while idx0 > 0 and (t1 - self._buf[idx0][0]) < 0.04:
            idx0 -= 1
        t0, f0 = self._buf[idx0]
        dt = max(t1 - t0, 1e-4)
        lin_v = (f1.pos - f0.pos) / dt
        lin_v[2] = 0.0
        delta = quat_norm_wxyz(quat_mul_wxyz(quat_conj_wxyz(f0.quat), f1.quat))
        if delta[0] < 0.0:
            delta = -delta
        return lin_v, (2.0 / dt) * delta[1:4]

    def _interpolate_or_extrapolate(self, t: float) -> SonicRefFrame:
        t_old, f_old = self._buf[0]
        if t <= t_old:
            return SonicRefFrame(f_old.pos.copy(), f_old.quat.copy(), f_old.jpos.copy(), np.zeros_like(f_old.jvel))

        t_new, f_new = self._buf[-1]
        if t >= t_new:
            dt_ex = t - t_new
            if dt_ex <= 1e-9 or self.cfg.extrapolation_mode == "clamp":
                return SonicRefFrame(f_new.pos.copy(), f_new.quat.copy(), f_new.jpos.copy(), np.zeros_like(f_new.jvel))
            lin_v, ang_v = self._estimate_newest_body_vel()
            tau = max(self.cfg.damped_tau_s, 1e-3)
            decay = math.exp(-dt_ex / tau)
            dt_eff = tau * (1.0 - decay)
            pos_ex = f_new.pos + lin_v * dt_eff
            jpos_ex = f_new.jpos + f_new.jvel * dt_eff
            if self._jpos_lo is not None and self._jpos_hi is not None:
                jpos_ex = np.clip(jpos_ex, self._jpos_lo, self._jpos_hi)
            drot = ang_v * dt_eff
            dn = float(np.linalg.norm(drot))
            if dn > self.cfg.max_extrap_rot_rad:
                drot *= self.cfg.max_extrap_rot_rad / dn
            if dn > 1e-8:
                dq_xyzw = Rotation.from_rotvec(drot).as_quat()
                quat_ex = quat_norm_wxyz(
                    quat_mul_wxyz(f_new.quat, np.array([dq_xyzw[3], dq_xyzw[0], dq_xyzw[1], dq_xyzw[2]]))
                )
            else:
                quat_ex = f_new.quat.copy()
            return SonicRefFrame(pos_ex, quat_ex, jpos_ex, f_new.jvel * decay)

        lo_i, hi_i = 0, len(self._buf) - 1
        while lo_i + 1 < hi_i:
            mid = (lo_i + hi_i) // 2
            if self._buf[mid][0] < t:
                lo_i = mid
            else:
                hi_i = mid
        t0, f0 = self._buf[lo_i]
        t1, f1 = self._buf[hi_i]
        span = t1 - t0
        alpha = min(1.0, max(0.0, (t - t0) / span)) if span > 1e-9 else 1.0
        return SonicRefFrame(
            pos=(1.0 - alpha) * f0.pos + alpha * f1.pos,
            quat=quat_slerp_wxyz(f0.quat, f1.quat, alpha),
            jpos=(1.0 - alpha) * f0.jpos + alpha * f1.jpos,
            jvel=(1.0 - alpha) * f0.jvel + alpha * f1.jvel,
        )

    def sample_window(self, now_s: float, offsets: Sequence[int]) -> Tuple[List[SonicRefFrame], str]:
        """Return ``(window_frames, status)`` where status in ``{'live', 'hold', 'degraded', 'init'}``."""
        off_t = tuple(int(k) for k in offsets)
        if not self._buf:
            return [], "init"

        if not self.is_fresh(now_s):
            if self.degraded(now_s):
                last = self._buf[-1][1]
                zero_f = SonicRefFrame(last.pos.copy(), last.quat.copy(), last.jpos.copy(), np.zeros_like(last.jvel))
                return [zero_f for _ in off_t], "degraded"
            if self._last_window is not None and self._last_offsets == off_t:
                held = [
                    SonicRefFrame(f.pos.copy(), f.quat.copy(), f.jpos.copy(), np.zeros_like(f.jvel))
                    for f in self._last_window
                ]
                return held, "hold"

        cursor = self._buf[-1][0] - self.cfg.cursor_delay_s
        win = [self._interpolate_or_extrapolate(cursor + k * self.cfg.policy_dt) for k in off_t]
        self._last_window = win
        self._last_offsets = off_t
        return win, "live"


class StreamingSonicPolicy:
    """Config-driven 50 Hz OpenLET SONIC ONNX tracker fed by live ``SonicRefFrame`` windows."""

    _TERM_NAMES = ("projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions")

    def __init__(self, onnx_path: Path | str, control_config: ControlConfig, *, n_ort_threads: int = 4) -> None:
        self.cfg = control_config
        sonic = control_config.rl_tracker.sonic
        self.xml_names = list(control_config.joint_names_xml)
        self.pol_names = list(sonic.policy_joint_order)
        self.n_dof = len(self.xml_names)
        self.xml_to_pol = np.array([self.xml_names.index(n) for n in self.pol_names], dtype=np.int64)
        self.pol_to_xml = np.array([self.pol_names.index(n) for n in self.xml_names], dtype=np.int64)
        self.joint_dir_pol = np.array(
            [float(sonic.joint_direction_by_joint.get(n, 1.0)) for n in self.pol_names], dtype=np.float64
        )
        self.default_pos_pol = np.array(
            [float(sonic.joint_default_pos_by_joint.get(n, 0.0)) for n in self.pol_names], dtype=np.float64
        )
        self.action_scale = float(sonic.action_scale)
        self.history_length = int(sonic.history_length)
        self.future_steps = tuple(int(k) for k in sonic.future_steps)
        self.boot_max = float(sonic.boot_max)
        self.policy_dt = 1.0 / float(control_config.rl_tracker.control_freq_hz)
        self.fixed_reference_yaw = bool(sonic.fixed_reference_yaw)

        self.pd = JointPDController(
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

        self._kin_model = mj.MjModel.from_xml_path(str(control_config.mjcf_xml))
        self._kin_data = mj.MjData(self._kin_model)
        self._imu_site_id = mj.mj_name2id(self._kin_model, mj.mjtObj.mjOBJ_SITE, sonic.imu_site)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(n_ort_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._output_name = self._session.get_outputs()[0].name

        n_fut = len(self.future_steps)
        self._prop_buf = np.empty((1, self.history_length * (6 + 3 * self.n_dof)), dtype=np.float32)
        self._boot_buf = np.empty((1, 1), dtype=np.float32)
        self._te_buf = np.empty((1, n_fut * self.n_dof), dtype=np.float32)
        self._target_buf = np.empty((1, n_fut * (2 * self.n_dof + 7)), dtype=np.float32)
        self._ori_buf = np.empty((1, n_fut * 6), dtype=np.float32)
        self.reset(np.zeros(self.n_dof))

    def reset(self, init_q_xml: np.ndarray) -> None:
        self._term_stacks = {k: deque(maxlen=self.history_length) for k in self._TERM_NAMES}
        self._history_initialized = False
        self._last_action_pol = np.zeros(self.n_dof, dtype=np.float64)
        self._q_des_xml = np.asarray(init_q_xml, dtype=np.float64).copy()
        self._ref_yaw_offset: float | None = None
        self._step_count = 0

    def _read_imu(self, qpos: np.ndarray, qvel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self._kin_data.qpos[:] = qpos
        self._kin_data.qvel[:] = qvel
        mj.mj_fwdPosition(self._kin_model, self._kin_data)
        mj.mj_fwdVelocity(self._kin_model, self._kin_data)
        rot = self._kin_data.site_xmat[self._imu_site_id].reshape(3, 3)
        quat = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(quat, rot.ravel())
        vel6 = np.zeros(6, dtype=np.float64)
        mj.mj_objectVelocity(self._kin_model, self._kin_data, mj.mjtObj.mjOBJ_SITE, self._imu_site_id, vel6, 1)
        return quat_norm_wxyz(quat), vel6[:3].copy()

    def step_policy(self, qpos: np.ndarray, qvel: np.ndarray, window: Sequence[SonicRefFrame]) -> np.ndarray:
        imu_quat, imu_gyro = self._read_imu(qpos, qvel)
        if self._ref_yaw_offset is None:
            self._ref_yaw_offset = relative_yaw_wxyz(imu_quat, window[0].quat)

        q_pol = self.joint_dir_pol * np.asarray(qpos[7 : 7 + self.n_dof], dtype=np.float64)[self.xml_to_pol]
        v_pol = self.joint_dir_pol * np.asarray(qvel[6 : 6 + self.n_dof], dtype=np.float64)[self.xml_to_pol]
        R_imu_T = quat_to_rotmat_wxyz(imu_quat).T
        proj_grav = R_imu_T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        curr_terms = {
            "projected_gravity": proj_grav,
            "base_ang_vel": imu_gyro,
            "joint_pos": q_pol - self.default_pos_pol,
            "joint_vel": v_pol,
            "actions": self._last_action_pol.copy(),
        }
        if not self._history_initialized:
            for k in self._TERM_NAMES:
                for _ in range(self.history_length):
                    self._term_stacks[k].append(curr_terms[k].copy())
            self._history_initialized = True
        else:
            for k in self._TERM_NAMES:
                self._term_stacks[k].append(curr_terms[k].copy())

        off = 0
        prop_flat = self._prop_buf[0]
        for k in self._TERM_NAMES:
            for hv in self._term_stacks[k]:
                sz = hv.size
                prop_flat[off : off + sz] = hv
                off += sz

        self._boot_buf[0, 0] = max(self.boot_max - float(self._step_count), 0.0) / self.boot_max
        yaw_a = (
            float(self._ref_yaw_offset)
            if self.fixed_reference_yaw
            else (yaw_from_quat_wxyz(imu_quat) - yaw_from_quat_wxyz(window[0].quat))
        )
        cy, sy = math.cos(yaw_a), math.sin(yaw_a)
        R_left = R_imu_T @ np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        n_fut = len(window)
        n_dof = self.n_dof
        te_flat = self._te_buf[0]
        tgt_flat = self._target_buf[0]
        ori_flat = self._ori_buf[0]
        fc_off = 0
        rv_off = n_fut * 2 * n_dof
        az_off = rv_off + n_fut * 6

        for i_k, wf in enumerate(window):
            if n_fut <= 1:
                lin_v = np.zeros(3)
                ang_v = np.zeros(3)
            else:
                if i_k == 0:
                    lin_v = (window[1].pos - window[0].pos) / self.policy_dt
                elif i_k == n_fut - 1:
                    lin_v = (window[-1].pos - window[-2].pos) / self.policy_dt
                else:
                    lin_v = (window[i_k + 1].pos - window[i_k - 1].pos) / (2.0 * self.policy_dt)
                j1 = min(i_k + 1, n_fut - 1)
                if j1 == i_k:
                    ang_v = np.zeros(3)
                else:
                    dq = quat_norm_wxyz(quat_mul_wxyz(quat_conj_wxyz(wf.quat), window[j1].quat))
                    if dq[0] < 0.0:
                        dq = -dq
                    ang_v = (2.0 / self.policy_dt) * dq[1:4]

            te_flat[i_k * n_dof : (i_k + 1) * n_dof] = wf.jpos - q_pol
            tgt_flat[fc_off : fc_off + n_dof] = wf.jpos
            fc_off += n_dof
            tgt_flat[fc_off : fc_off + n_dof] = wf.jvel
            fc_off += n_dof
            tgt_flat[rv_off : rv_off + 3] = lin_v
            tgt_flat[rv_off + 3 : rv_off + 6] = ang_v
            rv_off += 6
            tgt_flat[az_off + i_k] = wf.pos[2]

            rot_rel = R_left @ quat_to_rotmat_wxyz(wf.quat)
            o0 = i_k * 6
            ori_flat[o0 : o0 + 6] = [
                rot_rel[0, 0],
                rot_rel[0, 1],
                rot_rel[1, 0],
                rot_rel[1, 1],
                rot_rel[2, 0],
                rot_rel[2, 1],
            ]

        out = self._session.run(
            [self._output_name],
            {
                "prop": self._prop_buf,
                "boot": self._boot_buf,
                "tracking_error": self._te_buf,
                "target": self._target_buf,
                "rbt_cmd_mf": self._ori_buf,
            },
        )[0]
        act = np.asarray(out[0], dtype=np.float64)
        self._last_action_pol = act
        self._step_count += 1
        q_target_sim_pol = self.joint_dir_pol * (self.default_pos_pol + act * self.action_scale)
        self._q_des_xml = q_target_sim_pol[self.pol_to_xml]
        return act

    def compute_pd_torques(self, qpos: np.ndarray, qvel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.pd.compute_torques(
            qpos[7 : 7 + self.n_dof],
            qvel[6 : 6 + self.n_dof],
            self._q_des_xml,
            qd_des_xml=None,
        )
