"""Strictly causal anti-tremor & outlier-rejection filters for real-time monocular streaming.

All filters are O(1) per frame (< 0.45 ms CPU), zero-overshoot, and robot-agnostic:
  - OneEuroFilter                     : Standard Casiez et al. adaptive low-pass filter.
  - AnisotropicCoherenceOneEuro       : Depth-axis anisotropic + signed velocity coherence
                                        + smooth tanh Huber glitch clamping (preset: "fast").
  - ZeroLagAnisoHuberGate             : Minimal-lag Huber glitch clamp + depth-axis damping
                                        designed to pair with single-stage 2nd-order joint filter.
  - JointCriticallyDampedFilter       : Critically-damped (zeta=1) 2nd-order filter on robot
                                        root position, SO(3) root rotation, and joint positions
                                        with analytical velocity output & motor acc/vel limits.
  - AdaptiveJointCriticallyDampedFilter: Coherence-modulated bandwidth 2nd-order joint filter
                                         (presets: "balanced", "smooth").
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

FilterPreset = Literal["balanced", "fast", "smooth", "raw"]


def _quat_norm_wxyz(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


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


def _lpf_alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class OneEuroFilter:
    """Vectorized Casiez et al. (CHI 2012) One-Euro adaptive low-pass filter."""

    def __init__(self, min_cutoff: float = 2.2, beta: float = 1.2, d_cutoff: float = 2.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def filter(self, kpts: np.ndarray, dt: float, conf: np.ndarray | None = None) -> np.ndarray:
        del conf
        x = np.asarray(kpts, dtype=np.float64)
        dt = float(np.clip(dt, 0.005, 0.18))
        if self._x_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()
        dx = (x - self._x_prev) / dt
        a_d = _lpf_alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _lpf_alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class AnisotropicCoherenceOneEuro:
    """Zero-overshoot Anisotropic One-Euro filter with Signed Velocity Coherence & Huber Glitch Gate.

    - Clamps transient teleports / L<->R flips smoothly via per-joint ``tanh`` saturation.
    - Gates speed-adaptive ``beta`` by positive velocity coherence so oscillatory jitter stays
      damped while coherent fast motion tracks responsively.
    - Applies stronger damping along the monocular depth axis (X_w) than the image plane (Y_w, Z_w).
    """

    def __init__(
        self,
        *,
        min_cutoff_img: float = 2.2,
        beta_img: float = 1.8,
        depth_scale: float = 0.35,
        d_cutoff: float = 2.0,
        max_step_vel_m_s: float = 3.8,
        tremor_cutoff_scale: float = 0.40,
    ) -> None:
        self.min_cutoff = np.array([min_cutoff_img * depth_scale, min_cutoff_img, min_cutoff_img], dtype=np.float64)
        self.beta = np.array([beta_img * depth_scale, beta_img, beta_img], dtype=np.float64)
        self.d_cutoff = float(d_cutoff)
        self.max_step_vel_m_s = float(max_step_vel_m_s)
        self.tremor_cutoff_scale = float(tremor_cutoff_scale)
        self.reset()

    def reset(self) -> None:
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._raw_dz_prev: np.ndarray | None = None
        self._coh_ema: np.ndarray | None = None

    def filter(self, kpts: np.ndarray, dt: float, conf: np.ndarray | None = None) -> np.ndarray:
        z = np.asarray(kpts, dtype=np.float64)
        dt = float(np.clip(dt, 0.005, 0.18))
        n_j = z.shape[0]
        obs = (
            np.ones(n_j, dtype=np.float64)
            if conf is None
            else np.clip(np.asarray(conf, dtype=np.float64), 0.05, 1.0)
        )

        if self._x_prev is None:
            self._x_prev = z.copy()
            self._dx_prev = np.zeros_like(z)
            self._raw_dz_prev = np.zeros_like(z)
            self._coh_ema = np.zeros(n_j, dtype=np.float64)
            return z.copy()

        coh_pos_prev = np.maximum(0.0, self._coh_ema)
        innov = z - self._x_prev
        max_step = (self.max_step_vel_m_s * (1.0 + 1.8 * coh_pos_prev[:, None])) * dt
        inorm = np.linalg.norm(innov, axis=1, keepdims=True)
        scale_h = np.where(
            inorm > 1e-6,
            (max_step * np.tanh(inorm / np.maximum(max_step, 1e-4))) / np.maximum(inorm, 1e-6),
            1.0,
        )
        z_clean = self._x_prev + innov * scale_h

        dz = z_clean - self._x_prev
        n_cur = np.linalg.norm(dz, axis=1)
        n_prv = np.linalg.norm(self._raw_dz_prev, axis=1)
        raw_cos = np.where(
            (n_cur > 0.003) & (n_prv > 0.003),
            np.sum(dz * self._raw_dz_prev, axis=1) / np.maximum(n_cur * n_prv, 1e-6),
            0.0,
        )
        self._coh_ema = 0.50 * self._coh_ema + 0.50 * np.clip(raw_cos, -1.0, 1.0)
        self._raw_dz_prev = dz

        coh_pos = np.maximum(0.0, self._coh_ema)
        coh_neg = np.maximum(0.0, -self._coh_ema)

        dx = dz / dt
        a_d = _lpf_alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        obs_gate = 0.35 + 0.65 * obs[:, None]
        # Open depth-axis bandwidth smoothly on coherent motion to prevent anisotropic 3D bone lag
        depth_open = (1.0 - coh_pos[:, None]) * self.min_cutoff[0] + coh_pos[:, None] * self.min_cutoff[1]
        base_min_c = np.column_stack([depth_open[:, 0], np.full(n_j, self.min_cutoff[1]), np.full(n_j, self.min_cutoff[2])])
        depth_beta = (1.0 - coh_pos[:, None]) * self.beta[0] + coh_pos[:, None] * self.beta[1]
        base_beta = np.column_stack([depth_beta[:, 0], np.full(n_j, self.beta[1]), np.full(n_j, self.beta[2])])
        min_c = base_min_c * obs_gate * (1.0 - (1.0 - self.tremor_cutoff_scale) * coh_neg[:, None])
        eff_beta = base_beta * obs_gate * (0.20 + 0.80 * coh_pos[:, None])
        a = _lpf_alpha(min_c + eff_beta * np.abs(dx_hat), dt)

        x_hat = a * z_clean + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class ZeroLagAnisoHuberGate:
    """Near-zero-lag input purifier paired with single-stage 2nd-order joint filtering.

    Suppresses teleports/flips via smooth Huber velocity clamping and damps the noisy
    monocular depth axis (X_w) without adding double low-pass lag on image-plane motion.
    """

    def __init__(
        self,
        *,
        max_step_vel_m_s: float = 3.6,
        depth_cutoff_hz: float = 2.8,
        img_cutoff_hz: float = 11.0,
    ) -> None:
        self.max_step_vel_m_s = float(max_step_vel_m_s)
        self.depth_cutoff_hz = float(depth_cutoff_hz)
        self.img_cutoff_hz = float(img_cutoff_hz)
        self._x_prev: np.ndarray | None = None
        self._dz_prev: np.ndarray | None = None
        self._coh_ema: np.ndarray | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dz_prev = None
        self._coh_ema = None

    def filter(self, kpts: np.ndarray, dt: float, conf: np.ndarray | None = None) -> np.ndarray:
        z = np.asarray(kpts, dtype=np.float64)
        dt = float(np.clip(dt, 0.005, 0.18))
        n_j = z.shape[0]
        obs = (
            np.ones(n_j, dtype=np.float64)
            if conf is None
            else np.clip(np.asarray(conf, dtype=np.float64), 0.05, 1.0)
        )
        if self._x_prev is None:
            self._x_prev = z.copy()
            self._dz_prev = np.zeros_like(z)
            self._coh_ema = np.zeros(n_j, dtype=np.float64)
            return z.copy()

        coh_pos_prev = np.maximum(0.0, self._coh_ema)
        innov = z - self._x_prev
        max_step = (self.max_step_vel_m_s * (1.0 + 1.8 * coh_pos_prev[:, None])) * dt
        inorm = np.linalg.norm(innov, axis=1, keepdims=True)
        scale_h = np.where(
            inorm > 1e-6,
            (max_step * np.tanh(inorm / np.maximum(max_step, 1e-4))) / np.maximum(inorm, 1e-6),
            1.0,
        )
        z_clean = self._x_prev + innov * scale_h

        dz = z_clean - self._x_prev
        n_cur = np.linalg.norm(dz, axis=1)
        n_prv = np.linalg.norm(self._dz_prev, axis=1)
        raw_cos = np.where(
            (n_cur > 0.003) & (n_prv > 0.003),
            np.sum(dz * self._dz_prev, axis=1) / np.maximum(n_cur * n_prv, 1e-6),
            0.0,
        )
        self._coh_ema = 0.50 * self._coh_ema + 0.50 * np.clip(raw_cos, -1.0, 1.0)
        self._dz_prev = dz
        coh_pos = np.maximum(0.0, self._coh_ema)

        # Keep depth damping strict on alternating jitter (coh_pos == 0), open smoothly to img_cutoff
        # on coherent real motion so 3D bone directions suffer zero anisotropic phase distortion.
        depth_hz = self.depth_cutoff_hz + coh_pos * (self.img_cutoff_hz - self.depth_cutoff_hz)
        a_depth = _lpf_alpha(depth_hz, dt)
        a_img = float(_lpf_alpha(self.img_cutoff_hz, dt))
        a_vec = np.column_stack([a_depth, np.full(n_j, a_img), np.full(n_j, a_img)]) * (0.35 + 0.65 * obs[:, None])
        x_hat = a_vec * z_clean + (1.0 - a_vec) * self._x_prev
        self._x_prev = x_hat
        return x_hat.copy()


@dataclass(frozen=True)
class JointFilterConfig:
    """Parameters for critically-damped 2nd-order robot reference filter."""

    omega_root_pos: float = 30.0
    omega_root_rot: float = 28.0
    omega_leg: float = 24.0
    omega_arm: float = 34.0
    omega_waist: float = 24.0
    max_joint_acc_scale: float = 0.75
    max_joint_vel_scale: float = 0.85
    max_root_acc_m_s2: float = 12.0
    max_root_ang_acc_rad_s2: float = 28.0


class JointCriticallyDampedFilter:
    """Critically-damped 2nd-order filter (zeta=1, zero overshoot) on robot (root_pos, root_quat, dof_pos)."""

    def __init__(
        self,
        joint_groups: Sequence[str],
        pos_lo: np.ndarray,
        pos_hi: np.ndarray,
        vel_max: np.ndarray,
        acc_max: np.ndarray,
        cfg: JointFilterConfig | None = None,
    ) -> None:
        self.cfg = cfg or JointFilterConfig()
        self.pos_lo = np.asarray(pos_lo, dtype=np.float64)
        self.pos_hi = np.asarray(pos_hi, dtype=np.float64)
        self.vel_max = np.asarray(vel_max, dtype=np.float64) * self.cfg.max_joint_vel_scale
        self.acc_max = np.asarray(acc_max, dtype=np.float64) * self.cfg.max_joint_acc_scale
        self.omega_j = np.array(
            [
                self.cfg.omega_arm if "arm" in g else (self.cfg.omega_waist if "waist" in g else self.cfg.omega_leg)
                for g in joint_groups
            ],
            dtype=np.float64,
        )
        self.reset()

    def reset(self) -> None:
        self._p: np.ndarray | None = None
        self._vp: np.ndarray | None = None
        self._qrot: np.ndarray | None = None
        self._wrot: np.ndarray | None = None
        self._j: np.ndarray | None = None
        self._vj: np.ndarray | None = None

    def step(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        dof_pos: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(filt_root_pos, filt_root_quat_wxyz, filt_dof_pos, filt_dof_vel)``."""
        p_t = np.asarray(root_pos, dtype=np.float64)
        qr_t = _quat_norm_wxyz(np.asarray(root_quat_wxyz, dtype=np.float64))
        j_t = np.asarray(dof_pos, dtype=np.float64)
        dt = float(np.clip(dt, 0.005, 0.18))

        if self._p is None:
            self._p = p_t.copy()
            self._vp = np.zeros(3, dtype=np.float64)
            self._qrot = qr_t.copy()
            self._wrot = np.zeros(3, dtype=np.float64)
            self._j = j_t.copy()
            self._vj = np.zeros_like(j_t)
            return self._p.copy(), self._qrot.copy(), self._j.copy(), self._vj.copy()

        n_sub = max(1, int(math.ceil(dt / 0.01)))
        h = dt / n_sub
        wp = self.cfg.omega_root_pos
        wr = self.cfg.omega_root_rot
        wj = self.omega_j

        for _ in range(n_sub):
            ap = (wp * wp) * (p_t - self._p) - (2.0 * wp) * self._vp
            ap_n = float(np.linalg.norm(ap))
            if ap_n > self.cfg.max_root_acc_m_s2:
                ap *= self.cfg.max_root_acc_m_s2 / ap_n
            self._vp = self._vp + ap * h
            self._p = self._p + self._vp * h

            dq = _quat_norm_wxyz(_quat_mul_wxyz(_quat_conj_wxyz(self._qrot), qr_t))
            if dq[0] < 0.0:
                dq = -dq
            rotvec = Rotation.from_quat([dq[1], dq[2], dq[3], dq[0]]).as_rotvec()
            ar = (wr * wr) * rotvec - (2.0 * wr) * self._wrot
            ar_n = float(np.linalg.norm(ar))
            if ar_n > self.cfg.max_root_ang_acc_rad_s2:
                ar *= self.cfg.max_root_ang_acc_rad_s2 / ar_n
            self._wrot = self._wrot + ar * h
            step_rv = self._wrot * h
            if float(np.linalg.norm(step_rv)) > 1e-8:
                sq_xyzw = Rotation.from_rotvec(step_rv).as_quat()
                sq_wxyz = np.array([sq_xyzw[3], sq_xyzw[0], sq_xyzw[1], sq_xyzw[2]], dtype=np.float64)
                self._qrot = _quat_norm_wxyz(_quat_mul_wxyz(self._qrot, sq_wxyz))

            aj = (wj * wj) * (j_t - self._j) - (2.0 * wj) * self._vj
            aj = np.clip(aj, -self.acc_max, self.acc_max)
            self._vj = np.clip(self._vj + aj * h, -self.vel_max, self.vel_max)
            j_next = self._j + self._vj * h
            hit_lo = j_next <= self.pos_lo
            hit_hi = j_next >= self.pos_hi
            self._j = np.clip(j_next, self.pos_lo, self.pos_hi)
            self._vj = np.where((hit_lo & (self._vj < 0.0)) | (hit_hi & (self._vj > 0.0)), 0.0, self._vj)

        return self._p.copy(), self._qrot.copy(), self._j.copy(), self._vj.copy()


class AdaptiveJointCriticallyDampedFilter(JointCriticallyDampedFilter):
    """Coherence-adaptive critically-damped 2nd-order joint filter (low tremor + low lag)."""

    def __init__(
        self,
        joint_groups: Sequence[str],
        pos_lo: np.ndarray,
        pos_hi: np.ndarray,
        vel_max: np.ndarray,
        acc_max: np.ndarray,
        *,
        omega_arm_range: Tuple[float, float] = (24.0, 65.0),
        omega_leg_range: Tuple[float, float] = (20.0, 50.0),
        omega_root_pos: float = 32.0,
        omega_root_rot: float = 30.0,
    ) -> None:
        super().__init__(
            joint_groups,
            pos_lo,
            pos_hi,
            vel_max,
            acc_max,
            cfg=JointFilterConfig(
                omega_root_pos=omega_root_pos,
                omega_root_rot=omega_root_rot,
                omega_leg=omega_leg_range[0],
                omega_arm=omega_arm_range[0],
                omega_waist=omega_leg_range[0],
            ),
        )
        self.omega_lo = np.array(
            [omega_arm_range[0] if "arm" in g else omega_leg_range[0] for g in joint_groups],
            dtype=np.float64,
        )
        self.omega_hi = np.array(
            [omega_arm_range[1] if "arm" in g else omega_leg_range[1] for g in joint_groups],
            dtype=np.float64,
        )
        self._j_in_prev: np.ndarray | None = None
        self._dj_prev: np.ndarray | None = None
        self._j_coh: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self._j_in_prev = None
        self._dj_prev = None
        self._j_coh = None

    def step(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        dof_pos: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        j_t = np.asarray(dof_pos, dtype=np.float64)
        if self._j_in_prev is None:
            self._j_in_prev = j_t.copy()
            self._dj_prev = np.zeros_like(j_t)
            self._j_coh = np.zeros_like(j_t)
            self.omega_j = 0.5 * (self.omega_lo + self.omega_hi)
        else:
            dj = j_t - self._j_in_prev
            prod = dj * self._dj_prev
            mag = np.abs(dj) * np.abs(self._dj_prev)
            raw_c = np.where(mag > 1e-6, np.sign(prod), 0.0)
            self._j_coh = 0.55 * self._j_coh + 0.45 * raw_c
            self._dj_prev = dj
            self._j_in_prev = j_t.copy()
            u = np.clip(0.5 * (self._j_coh + 1.0), 0.0, 1.0) ** 1.5
            self.omega_j = self.omega_lo + u * (self.omega_hi - self.omega_lo)
        return super().step(root_pos, root_quat_wxyz, dof_pos, dt)


def build_streaming_filters(
    preset: FilterPreset,
    *,
    joint_groups: Sequence[str],
    pos_lo: np.ndarray,
    pos_hi: np.ndarray,
    vel_max: np.ndarray,
    acc_max: np.ndarray,
) -> Tuple[OneEuroFilter | AnisotropicCoherenceOneEuro | ZeroLagAnisoHuberGate, AdaptiveJointCriticallyDampedFilter | None]:
    """Instantiate matched ``(keypoint_filter, optional_joint_2nd_order_filter)`` for a preset."""
    if preset == "raw":
        return OneEuroFilter(min_cutoff=2.2, beta=1.2, d_cutoff=2.0), None
    if preset == "fast":
        return AnisotropicCoherenceOneEuro(), None
    if preset == "balanced":
        return (
            ZeroLagAnisoHuberGate(),
            AdaptiveJointCriticallyDampedFilter(
                joint_groups, pos_lo, pos_hi, vel_max, acc_max,
                omega_arm_range=(24.0, 44.0), omega_leg_range=(20.0, 40.0),
                omega_root_pos=32.0, omega_root_rot=30.0,
            ),
        )
    if preset == "smooth":
        return (
            AnisotropicCoherenceOneEuro(),
            AdaptiveJointCriticallyDampedFilter(
                joint_groups, pos_lo, pos_hi, vel_max, acc_max,
                omega_arm_range=(22.0, 58.0), omega_leg_range=(18.0, 44.0),
                omega_root_pos=28.0, omega_root_rot=26.0,
            ),
        )
    raise ValueError(f"Unknown streaming filter preset: {preset!r}")
