"""Strictly causal (zero-lookahead) real-time human-to-humanoid kinodynamic retargeter.

Processes one SMPL-24 3D keypoint frame at a time (< 2 ms CPU) with:
  1) Causal first-frame calibration (gravity tilt, floor Z, anthropometric scale, yaw).
  2) Optional exact face-to-face Mirror Mode (lateral reflection + SMPL-24 L<->R swap).
  3) Modular causal anti-tremor filtering (`balanced`, `fast`, `smooth`, `raw`).
  4) Continuous per-limb observability MAP (zero if/else partial-body / occlusion handling).
  5) Warm-started single-frame Gauss-Newton kinodynamic IK with 4-corner sole zero-penetration,
     causal DCM capture-point hull balance, stance anchoring, knee protection, and slew clamping.
  6) Optional critically-damped 2nd-order joint filter with post-filter FK floor protection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Tuple

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from video_to_movement.common import (
    compute_self_collision_residuals,
    load_robot_config,
    resolve_self_collision_geom_pairs,
)
from video_to_movement.control import ControlConfig
from video_to_movement.retargeting import load_retargeting_config

from .filters import FilterPreset, build_streaming_filters
from .live_buffer import SonicRefFrame, quat_norm_wxyz
from .observability import CausalObservabilityTracker, SMPL24_LR_SWAP


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def _unit3(v: np.ndarray, fallback: Tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array(fallback, dtype=np.float64)
    return v / n


def _soft_upright(torso_up: np.ndarray, max_tilt_deg: float = 14.0) -> np.ndarray:
    tz = max(-1.0, min(1.0, float(torso_up[2])))
    tilt = math.acos(tz)
    max_r = math.radians(max_tilt_deg)
    eff = max_r * math.tanh(tilt / max(max_r, 1e-6))
    if eff < 1e-4 or tilt < 1e-5:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hn = math.hypot(float(torso_up[0]), float(torso_up[1]))
    if hn < 1e-6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    s = math.sin(eff) / hn
    return np.array([torso_up[0] * s, torso_up[1] * s, math.cos(eff)], dtype=np.float64)


@dataclass
class CausalRetargetConfig:
    """Configuration for causal real-time kinodynamic streaming retargeter."""

    filter_preset: FilterPreset = "balanced"
    use_dcm_balance: bool = True
    use_stance_anchor: bool = True
    use_acc_damping: bool = True
    use_slew_clamp: bool = True
    use_observability_map: bool = True
    mirror_mode: bool = False
    n_iters: int = 4
    init_iters: int = 12
    lm_damping: float = 1.2
    max_pelvis_jump_m: float = 0.35
    max_planar_speed_m_s: float = 0.95
    max_yaw_rate_rad_s: float = 2.8
    max_joint_vel_scale: float = 0.85
    w_vel_root: float = 0.010
    w_vel_leg: float = 0.008
    w_vel_arm: float = 0.003
    w_acc_root: float = 0.012
    w_acc_leg: float = 0.010
    w_acc_arm: float = 0.004
    acc_momentum_gamma: float = 0.30
    dcm_gain_s: float = 0.22
    dcm_cap_m: float = 0.10
    w_dcm_hull: float = 950.0
    w_anchor_slip: float = 220.0
    w_travel_step: float = 180.0
    w_prior_unobs_leg: float = 22.0
    w_prior_unobs_arm: float = 14.0
    w_prior_unobs_waist: float = 8.0
    w_unobs_foot_home: float = 140.0
    nominal_stance_half_width_m: float = 0.095
    obs_ema_alpha: float = 0.28
    leg_inversion_z_m: float = -0.10
    stand_blend_rate_s: float = 0.6


@dataclass
class CausalStepOutput:
    """Per-frame output of ``CausalKinodynamicRetargeter``."""

    sonic_frame: SonicRefFrame
    qpos_xml: np.ndarray  # (7 + n_dof,)
    foot_contact: np.ndarray  # (2,)
    state: str  # "TRACKING" | "HOLD" | "SAFE_STAND"
    valid: bool
    compute_ms: float
    upper_obs: float = 1.0
    lower_obs: float = 1.0


class CausalKinodynamicRetargeter:
    """Strict zero-lookahead streaming retargeter outputting OpenLET SONIC frames."""

    def __init__(
        self,
        robot_config_path: str | Path,
        retarget_config_path: str | Path,
        control_config: ControlConfig,
        cfg: CausalRetargetConfig | None = None,
    ) -> None:
        self.cfg = cfg or CausalRetargetConfig()
        self.robot_cfg = load_robot_config(robot_config_path)
        self.ret_cfg = load_retargeting_config(retarget_config_path)
        self.ctrl_cfg = control_config
        self.ucfg = self.ret_cfg.unified
        self.geom = self.robot_cfg.kinodynamic_geometry
        if self.geom is None or self.robot_cfg.mjcf_xml is None or self.robot_cfg.xml_order is None:
            raise ValueError("RobotConfig must define mjcf_xml, xml_order, and kinodynamic_geometry.")

        self.model = mj.MjModel.from_xml_path(str(self.robot_cfg.mjcf_xml))
        self.data = mj.MjData(self.model)

        self.n_dof = len(self.robot_cfg.xml_order)
        self.nv = 6 + self.n_dof
        self.nq_full = int(self.model.nq)
        self.nv_full = int(self.model.nv)

        lo_raw = np.asarray(self.ctrl_cfg.pos_min_xml, dtype=np.float64)
        hi_raw = np.asarray(self.ctrl_cfg.pos_max_xml, dtype=np.float64)
        margin = np.minimum(self.ucfg.joint_limit_margin_rad, 0.1 * (hi_raw - lo_raw))
        self.pos_lo = lo_raw + margin
        self.pos_hi = hi_raw - margin
        self.vel_max = np.array([float(j.get("vel_limit_rad_s", 8.0)) for j in self.robot_cfg.joints], dtype=np.float64)
        self.acc_max = np.array([float(j.get("acc_limit_rad_s2", 80.0)) for j in self.robot_cfg.joints], dtype=np.float64)

        def _bid(name: str) -> int:
            b = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise ValueError(f"Body '{name}' not found in MJCF")
            return int(b)

        self.b_pelvis = _bid(self.geom.pelvis_body)
        self.b_torso = _bid(self.geom.torso_body)
        self.b_lsh = _bid(self.geom.shoulder_bodies[0])
        self.b_rsh = _bid(self.geom.shoulder_bodies[1])
        self.b_lel = _bid(self.geom.elbow_bodies[0])
        self.b_rel = _bid(self.geom.elbow_bodies[1])
        self.b_lfoot = _bid(self.geom.foot_bodies[0])
        self.b_rfoot = _bid(self.geom.foot_bodies[1])
        self.b_root = int(self.model.body_rootid[self.b_pelvis])

        sonic = control_config.rl_tracker.sonic
        self.imu_site_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, sonic.imu_site)

        xml_names = list(control_config.joint_names_xml)
        pol_names = list(sonic.policy_joint_order)
        self.xml_to_pol = np.array([xml_names.index(n) for n in pol_names], dtype=np.int64)
        self.joint_dir_pol = np.array(
            [float(sonic.joint_direction_by_joint.get(n, 1.0)) for n in pol_names], dtype=np.float64
        )
        self.pos_lo_pol = np.minimum(
            self.joint_dir_pol * self.pos_lo[self.xml_to_pol],
            self.joint_dir_pol * self.pos_hi[self.xml_to_pol],
        )
        self.pos_hi_pol = np.maximum(
            self.joint_dir_pol * self.pos_lo[self.xml_to_pol],
            self.joint_dir_pol * self.pos_hi[self.xml_to_pol],
        )

        self.wrist_local = np.asarray(self.geom.wrist_offset_local_m, dtype=np.float64)
        self.sole_corners = np.asarray(self.geom.sole_corners_local_m, dtype=np.float64)
        self.sole_center = np.asarray(self.geom.sole_center_local_m, dtype=np.float64)
        self.knee_idx = [xml_names.index(k) for k in self.ucfg.knee_joints if k in xml_names]

        groups = [str(j.get("group", "")) for j in self.robot_cfg.joints]
        self.joint_groups = groups
        self.l_arm_idx = [i for i, g in enumerate(groups) if g == "left_arm"]
        self.r_arm_idx = [i for i, g in enumerate(groups) if g == "right_arm"]
        self.elbow_idx = [
            idx[-1] for idx in (self.l_arm_idx, self.r_arm_idx) if idx
        ]
        self.w_vel_vec = np.empty(self.nv, dtype=np.float64)
        self.w_acc_vec = np.empty(self.nv, dtype=np.float64)
        self.w_vel_vec[:6] = self.cfg.w_vel_root
        self.w_acc_vec[:6] = self.cfg.w_acc_root
        for j_i, g in enumerate(groups):
            if "arm" in g:
                self.w_vel_vec[6 + j_i] = self.cfg.w_vel_arm
                self.w_acc_vec[6 + j_i] = self.cfg.w_acc_arm
            else:
                self.w_vel_vec[6 + j_i] = self.cfg.w_vel_leg
                self.w_acc_vec[6 + j_i] = self.cfg.w_acc_leg

        # Robot-agnostic standing neutral pose loaded strictly from robot_*.yaml
        self.q_stand_xml = np.array(
            [float(self.robot_cfg.default_standing_dof_pos.get(n, 0.0)) for n in xml_names],
            dtype=np.float64,
        )
        if not self.robot_cfg.default_standing_dof_pos:
            for ki in self.knee_idx:
                self.q_stand_xml[ki] = max(0.28, self.ucfg.min_knee_flex_rad)
        self.q_stand_xml = np.clip(self.q_stand_xml, self.pos_lo, self.pos_hi)

        self.q_stand_full = np.zeros(self.nq_full, dtype=np.float64)
        self.q_stand_full[2] = self.geom.nominal_pelvis_height_m
        self.q_stand_full[3] = 1.0
        self.q_stand_full[7 : 7 + self.n_dof] = self.q_stand_xml

        self._jp_buf = np.zeros((3, self.nv_full), dtype=np.float64)
        self._jp2_buf = np.zeros((3, self.nv_full), dtype=np.float64)
        self._jr_buf = np.zeros((3, self.nv_full), dtype=np.float64)
        self._jcom_buf = np.zeros((3, self.nv_full), dtype=np.float64)
        self._fromto_buf = np.zeros(6, dtype=np.float64)
        self._omega_lipm = float(math.sqrt(9.81 / max(self.geom.nominal_pelvis_height_m, 0.30)))
        self._self_coll_groups = (
            resolve_self_collision_geom_pairs(self.model, self.geom.self_collision_body_pairs)
            if (self.ucfg.w_self_coll > 0.0 and self.ucfg.self_collision_margin_m > 0.0)
            else []
        )

        self.reset()

    def reset(self) -> None:
        self._calibrated = False
        self._R_grav = np.eye(3, dtype=np.float64)
        self._floor_z = 0.0
        self._leg_scale = 1.0
        self._init_pel_xy = np.zeros(2, dtype=np.float64)
        self._init_yaw = 0.0

        self._kpt_filter, self._joint_filter = build_streaming_filters(
            self.cfg.filter_preset,
            joint_groups=self.joint_groups,
            pos_lo=self.pos_lo,
            pos_hi=self.pos_hi,
            vel_max=self.vel_max,
            acc_max=self.acc_max,
        )
        self._obs_tracker = CausalObservabilityTracker(
            ema_alpha=self.cfg.obs_ema_alpha,
            mirror_mode=self.cfg.mirror_mode,
            leg_inversion_z_m=self.cfg.leg_inversion_z_m,
        )

        self._prev_kpts: np.ndarray | None = None
        self._prev_time: float | None = None
        self._prev_pel_yaw = 0.0
        self._prev_raw_pel_yaw = 0.0
        self._prev_foot_pos = np.zeros((2, 3), dtype=np.float64)
        self._contact_state = np.ones(2, dtype=np.float64)
        self._stance_anchor_xy = np.zeros((2, 2), dtype=np.float64)
        self._anchor_init = False

        self._q_curr = self.q_stand_full.copy()
        self._q_prev = self.q_stand_full.copy()
        self._q_prev2 = self.q_stand_full.copy()
        self._com_prev: np.ndarray | None = None
        self._com_vel = np.zeros(2, dtype=np.float64)
        self._prev_anchor_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._missing_dur_s = 0.0
        self._last_output: CausalStepOutput | None = None

    def _apply_mirror(self, k3: np.ndarray) -> np.ndarray:
        if not self.cfg.mirror_mode:
            return k3
        km = k3[SMPL24_LR_SWAP].copy()
        km[:, 1] = 2.0 * self._init_pel_xy[1] - km[:, 1]
        return km

    def _calibrate_first_frame(self, k3: np.ndarray, kpts_conf: np.ndarray | None = None) -> None:
        c24 = (
            np.ones(24, dtype=np.float64)
            if kpts_conf is None
            else np.clip(np.asarray(kpts_conf, dtype=np.float64), 0.0, 1.0)
        )
        o_legs = float(np.mean(c24[[4, 5, 7, 8]]))
        o_hips = float(np.mean(c24[[1, 2]]))

        sh_mid = 0.5 * (k3[16] + k3[17])
        ank_mid = 0.5 * (k3[7] + k3[8])
        pel = k3[0]
        w_col = 0.70 * o_legs
        up_est = _unit3(w_col * _unit3(sh_mid - ank_mid) + (1.0 - w_col) * _unit3(sh_mid - pel))
        z_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tilt = math.acos(max(-1.0, min(1.0, float(np.dot(up_est, z_w)))))
        max_r = math.radians(self.ucfg.max_gravity_corr_deg)
        if math.degrees(tilt) >= 1.5:
            corr = min(tilt, max_r)
            axis = np.cross(up_est, z_w)
            an = float(np.linalg.norm(axis))
            if an > 1e-6:
                self._R_grav = Rotation.from_rotvec((axis / an) * corr).as_matrix()

        kl = k3 @ self._R_grav.T
        min_fz = float(min(kl[7, 2], kl[8, 2], kl[10, 2], kl[11, 2]))
        pel_h_obs = float(kl[0, 2] - min_fz)
        w_fl = o_legs if (0.35 <= pel_h_obs <= 1.35) else 0.0
        self._floor_z = w_fl * min_fz + (1.0 - w_fl) * (float(kl[0, 2]) - 0.90)
        kl[:, 2] -= self._floor_z

        h_leg = max(float(kl[0, 2] - 0.5 * (kl[7, 2] + kl[8, 2])), 0.35)
        h_torso = max(float(np.linalg.norm(0.5 * (kl[16] + kl[17]) - kl[0])), 0.25)
        scale_leg = self.geom.nominal_leg_length_m / h_leg
        scale_torso = self.geom.nominal_leg_length_m / (h_torso * 1.72)
        self._leg_scale = float(
            np.clip((o_legs * scale_leg + 0.35 * scale_torso) / (o_legs + 0.35), 0.55, 1.15)
        )
        self._init_pel_xy = kl[0, :2].copy()

        hip_lat = (kl[1] - kl[2])[:2]
        sh_lat = (kl[16] - kl[17])[:2]
        lat = o_hips * hip_lat + sh_lat
        fwd = np.array([lat[1], -lat[0]], dtype=np.float64)
        self._init_yaw = float(math.atan2(fwd[1], fwd[0])) if float(np.linalg.norm(fwd)) > 1e-4 else 0.0
        init_eff_yaw = -self._init_yaw if self.cfg.mirror_mode else self._init_yaw
        self._prev_pel_yaw = init_eff_yaw
        self._prev_raw_pel_yaw = init_eff_yaw
        self._calibrated = True

    def _jac_body_pos(self, bid: int) -> np.ndarray:
        mj.mj_jacBody(self.model, self.data, self._jp_buf, None, bid)
        return self._jp_buf[:, : self.nv].copy()

    def _jac_body_rot(self, bid: int) -> np.ndarray:
        mj.mj_jacBody(self.model, self.data, None, self._jr_buf, bid)
        return self._jr_buf[:, : self.nv].copy()

    def _jac_point(self, bid: int, pt_w: np.ndarray) -> np.ndarray:
        mj.mj_jac(self.model, self.data, self._jp_buf, None, pt_w, bid)
        return self._jp_buf[:, : self.nv].copy()

    def _enforce_floor_lift(self, q_full: np.ndarray) -> None:
        self.data.qpos[:] = q_full
        mj.mj_fwdPosition(self.model, self.data)
        min_z = 1e9
        for bid in (self.b_lfoot, self.b_rfoot):
            R = self.data.xmat[bid].reshape(3, 3)
            cw = self.data.xpos[bid][None, :] + (self.sole_corners @ R.T)
            min_z = min(min_z, float(np.min(cw[:, 2])))
        if min_z < self.ucfg.resample_floor_lift_m:
            q_full[2] += self.ucfg.resample_floor_lift_m - min_z
            self.data.qpos[2] = q_full[2]
            mj.mj_fwdPosition(self.model, self.data)

    def _finalize_sonic_frame(
        self,
        q_full: np.ndarray,
        qd_xml: np.ndarray,
        dt: float,
    ) -> Tuple[SonicRefFrame, np.ndarray]:
        q_out = q_full.copy()
        qd_out = qd_xml
        if self._joint_filter is not None:
            fp, fq_wxyz, fj, fvj = self._joint_filter.step(
                q_out[:3], q_out[3:7], q_out[7 : 7 + self.n_dof], dt
            )
            q_out[:3] = fp
            q_out[3:7] = fq_wxyz
            q_out[7 : 7 + self.n_dof] = fj
            qd_out = fvj
            self._enforce_floor_lift(q_out)
        else:
            self.data.qpos[:] = q_out
            mj.mj_fwdPosition(self.model, self.data)

        pos = self.data.site_xpos[self.imu_site_id].copy()
        rot = self.data.site_xmat[self.imu_site_id].reshape(3, 3)
        quat = np.zeros(4, dtype=np.float64)
        mj.mju_mat2Quat(quat, rot.ravel())
        quat = quat_norm_wxyz(quat)
        if float(np.dot(quat, self._prev_anchor_quat)) < 0.0:
            quat = -quat
        self._prev_anchor_quat = quat.copy()

        q_xml = q_out[7 : 7 + self.n_dof]
        jpos_pol = self.joint_dir_pol * q_xml[self.xml_to_pol]
        jvel_pol = self.joint_dir_pol * qd_out[self.xml_to_pol]
        return SonicRefFrame(pos=pos, quat=quat, jpos=jpos_pol, jvel=jvel_pol), q_out[: 7 + self.n_dof].copy()

    def _handle_missing_or_outlier(self, dt: float) -> CausalStepOutput:
        t0 = time.perf_counter()
        self._missing_dur_s += dt
        if self._missing_dur_s <= 0.35:
            sf, qpos_out = self._finalize_sonic_frame(self._q_curr, np.zeros(self.n_dof, dtype=np.float64), dt)
            out = CausalStepOutput(
                sf, qpos_out, self._contact_state.copy(), "HOLD", True, (time.perf_counter() - t0) * 1000.0
            )
            self._last_output = out
            return out

        alpha = min(1.0, dt / max(self.cfg.stand_blend_rate_s, 0.1))
        q_next = self._q_curr.copy()
        q_next[7 : 7 + self.n_dof] = (1.0 - alpha) * self._q_curr[7 : 7 + self.n_dof] + alpha * self.q_stand_xml
        q_xyzw = np.array([self._q_curr[4], self._q_curr[5], self._q_curr[6], self._q_curr[3]])
        yaw = float(Rotation.from_quat(q_xyzw).as_euler("xyz")[2])
        q_up = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)
        if float(np.dot(q_up, self._q_curr[3:7])) < 0.0:
            q_up = -q_up
        q_next[3:7] = quat_norm_wxyz((1.0 - alpha) * self._q_curr[3:7] + alpha * q_up)
        q_next[2] = (1.0 - alpha) * self._q_curr[2] + alpha * self.geom.nominal_pelvis_height_m
        self._enforce_floor_lift(q_next)

        qd_xml = (q_next[7 : 7 + self.n_dof] - self._q_curr[7 : 7 + self.n_dof]) / max(dt, 1e-4)
        self._q_prev2 = self._q_prev.copy()
        self._q_prev = self._q_curr.copy()
        self._q_curr = q_next
        sf, qpos_out = self._finalize_sonic_frame(self._q_curr, qd_xml, dt)
        out = CausalStepOutput(
            sf, qpos_out, np.ones(2, dtype=np.float64), "SAFE_STAND", True, (time.perf_counter() - t0) * 1000.0
        )
        self._last_output = out
        return out

    def step(
        self,
        kpts_3d: np.ndarray | None,
        timestamp_s: float,
        *,
        valid: bool = True,
        kpts_conf: np.ndarray | None = None,
    ) -> CausalStepOutput:
        """Process one incoming 3D skeleton frame strictly causally."""
        t_start = time.perf_counter()
        dt = (timestamp_s - self._prev_time) if self._prev_time is not None else (1.0 / 30.0)
        dt = float(np.clip(dt, 0.005, 0.15))
        self._prev_time = float(timestamp_s)

        if not valid or kpts_3d is None or not np.all(np.isfinite(kpts_3d)):
            if not self._calibrated:
                sf, qpos_out = self._finalize_sonic_frame(self._q_curr, np.zeros(self.n_dof), dt)
                return CausalStepOutput(
                    sf, qpos_out, np.ones(2), "HOLD", False, (time.perf_counter() - t_start) * 1000.0, 0.0, 0.0
                )
            return self._handle_missing_or_outlier(dt)

        k3_raw = np.asarray(kpts_3d, dtype=np.float64)
        is_first = not self._calibrated
        if is_first:
            self._calibrate_first_frame(k3_raw, kpts_conf=kpts_conf)

        kl = k3_raw @ self._R_grav.T
        kl[:, 2] -= self._floor_z
        kl = self._apply_mirror(kl)
        kl_aligned = np.column_stack([kl[:, :2] - self._init_pel_xy[None, :], kl[:, 2]])

        if self.cfg.use_observability_map:
            obs = self._obs_tracker.update(kl_aligned, kpts_conf, dt)
        else:
            obs = {k: 1.0 for k in CausalObservabilityTracker._KEYS}
        o_l_uarm, o_l_farm = obs["l_uarm"], obs["l_farm"]
        o_r_uarm, o_r_farm = obs["r_uarm"], obs["r_farm"]
        o_l_leg, o_r_leg = obs["l_leg"], obs["r_leg"]
        o_lower = 0.5 * (o_l_leg + o_r_leg)
        o_hips = obs["hips"]
        o_upper = 0.25 * (o_l_uarm + o_l_farm + o_r_uarm + o_r_farm)

        if o_lower > 0.75:
            h_leg_now = max(float(kl_aligned[0, 2] - 0.5 * (kl_aligned[7, 2] + kl_aligned[8, 2])), 0.35)
            s_now = float(np.clip(self.geom.nominal_leg_length_m / h_leg_now, 0.55, 1.15))
            self._leg_scale = 0.985 * self._leg_scale + 0.015 * s_now

        if self._prev_kpts is not None:
            anc_cur = o_hips * kl_aligned[0] + (1.0 - o_hips) * (0.5 * (kl_aligned[16] + kl_aligned[17]))
            anc_prev = o_hips * self._prev_kpts[0] + (1.0 - o_hips) * (0.5 * (self._prev_kpts[16] + self._prev_kpts[17]))
            if float(np.linalg.norm(anc_cur - anc_prev)) > self.cfg.max_pelvis_jump_m:
                return self._handle_missing_or_outlier(dt)

        self._missing_dur_s = 0.0
        ext_conf = None
        if kpts_conf is not None:
            ext_conf = np.clip(np.asarray(kpts_conf, dtype=np.float64), 0.0, 1.0)
            if self.cfg.mirror_mode:
                ext_conf = ext_conf[SMPL24_LR_SWAP]
        k_filt = self._kpt_filter.filter(kl_aligned, dt, conf=ext_conf)

        l_fz = min(float(k_filt[7, 2]), float(k_filt[10, 2]))
        r_fz = min(float(k_filt[8, 2]), float(k_filt[11, 2]))
        if self._prev_kpts is None:
            self._prev_foot_pos[0] = 0.5 * (k_filt[7] + k_filt[10])
            self._prev_foot_pos[1] = 0.5 * (k_filt[8] + k_filt[11])
            foot_spd = np.zeros(2, dtype=np.float64)
            pel_vel_xy = np.zeros(2, dtype=np.float64)
        else:
            f0 = 0.5 * (k_filt[7] + k_filt[10])
            f1 = 0.5 * (k_filt[8] + k_filt[11])
            foot_spd = np.array(
                [
                    float(np.linalg.norm((f0 - self._prev_foot_pos[0])[:2])) / dt,
                    float(np.linalg.norm((f1 - self._prev_foot_pos[1])[:2])) / dt,
                ],
                dtype=np.float64,
            )
            self._prev_foot_pos[0] = f0
            self._prev_foot_pos[1] = f1
            raw_v = (k_filt[0, :2] - self._prev_kpts[0, :2]) * self._leg_scale / dt
            spd = float(np.linalg.norm(raw_v))
            if spd > 1e-6:
                cap = self.cfg.max_planar_speed_m_s
                eff_spd = cap * math.tanh(spd / cap)
                pel_vel_xy = (o_lower * eff_spd / spd) * raw_v
            else:
                pel_vel_xy = np.zeros(2, dtype=np.float64)

        self._prev_kpts = k_filt.copy()

        f_heights = np.array([max(0.0, l_fz), max(0.0, r_fz)], dtype=np.float64)
        o_legs_pair = (o_l_leg, o_r_leg)
        for s in range(2):
            ph = math.exp(-((f_heights[s] / max(self.ucfg.contact_h_sigma_m, 0.01)) ** 2))
            pv = math.exp(-((max(0.0, foot_spd[s] - 0.12) / 0.30) ** 2))
            p_raw = o_legs_pair[s] * (ph * pv) + (1.0 - o_legs_pair[s]) * 1.0
            prev_c = self._contact_state[s]
            target_c = p_raw if prev_c < 0.5 else min(1.0, p_raw + 0.15)
            self._contact_state[s] = 0.45 * prev_c + 0.55 * target_c
        if max(self._contact_state[0], self._contact_state[1]) < 0.35 and min(f_heights) < 0.09:
            dom = int(np.argmin(f_heights))
            self._contact_state[dom] = max(self._contact_state[dom], 0.85)
        c_l, c_r = float(self._contact_state[0]), float(self._contact_state[1])

        l_uarm_t = _unit3(k_filt[18] - k_filt[16], (0.0, 0.0, -1.0))
        l_farm_t = _unit3(k_filt[20] - k_filt[18], (0.0, 0.0, -1.0))
        r_uarm_t = _unit3(k_filt[19] - k_filt[17], (0.0, 0.0, -1.0))
        r_farm_t = _unit3(k_filt[21] - k_filt[19], (0.0, 0.0, -1.0))
        l_ank_rel = (k_filt[7] - k_filt[0]) * self._leg_scale
        r_ank_rel = (k_filt[8] - k_filt[0]) * self._leg_scale

        hip_lat = (k_filt[1] - k_filt[2])[:2]
        sh_lat = (k_filt[16] - k_filt[17])[:2]
        blended_lat = o_hips * hip_lat + (1.0 - 0.65 * o_hips) * sh_lat
        pel_fwd = np.array([blended_lat[1], -blended_lat[0]], dtype=np.float64)
        sh_fwd = np.array([sh_lat[1], -sh_lat[0]], dtype=np.float64)
        raw_pel_yaw_wrapped = (
            math.atan2(pel_fwd[1], pel_fwd[0]) if float(np.linalg.norm(pel_fwd)) > 1e-4 else self._prev_raw_pel_yaw
        )
        d_raw = math.atan2(
            math.sin(raw_pel_yaw_wrapped - self._prev_raw_pel_yaw),
            math.cos(raw_pel_yaw_wrapped - self._prev_raw_pel_yaw),
        )
        raw_pel_yaw = self._prev_raw_pel_yaw + d_raw
        self._prev_raw_pel_yaw = raw_pel_yaw

        step_cap = self.cfg.max_yaw_rate_rad_s * dt
        err_y = raw_pel_yaw - self._prev_pel_yaw
        yaw_follow = 0.25 + 0.75 * o_lower
        pel_yaw = self._prev_pel_yaw + (yaw_follow * step_cap) * math.tanh(err_y / max(step_cap, 1e-6))
        self._prev_pel_yaw = pel_yaw

        yaw_corr = pel_yaw - raw_pel_yaw
        cy_c, sy_c = math.cos(yaw_corr), math.sin(yaw_corr)
        R_yc = np.array([[cy_c, -sy_c, 0.0], [sy_c, cy_c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        if abs(yaw_corr) > 1e-5:
            l_uarm_t = R_yc @ l_uarm_t
            l_farm_t = R_yc @ l_farm_t
            r_uarm_t = R_yc @ r_uarm_t
            r_farm_t = R_yc @ r_farm_t
            l_ank_rel = R_yc @ l_ank_rel
            r_ank_rel = R_yc @ r_ank_rel

        raw_sh_yaw = math.atan2(sh_fwd[1], sh_fwd[0]) if float(np.linalg.norm(sh_fwd)) > 1e-4 else raw_pel_yaw
        dy_t = math.atan2(math.sin(raw_sh_yaw - raw_pel_yaw), math.cos(raw_sh_yaw - raw_pel_yaw))
        torso_yaw = pel_yaw + max(-0.70, min(0.70, dy_t))
        foot_fwd_l_raw = _unit3(
            np.array([k_filt[10, 0] - k_filt[7, 0], k_filt[10, 1] - k_filt[7, 1], 0.0]),
            (math.cos(raw_pel_yaw), math.sin(raw_pel_yaw), 0.0),
        )[:2]
        foot_fwd_r_raw = _unit3(
            np.array([k_filt[11, 0] - k_filt[8, 0], k_filt[11, 1] - k_filt[8, 1], 0.0]),
            (math.cos(raw_pel_yaw), math.sin(raw_pel_yaw), 0.0),
        )[:2]
        foot_fwd_l = np.array(
            [cy_c * foot_fwd_l_raw[0] - sy_c * foot_fwd_l_raw[1], sy_c * foot_fwd_l_raw[0] + cy_c * foot_fwd_l_raw[1]]
        )
        foot_fwd_r = np.array(
            [cy_c * foot_fwd_r_raw[0] - sy_c * foot_fwd_r_raw[1], sy_c * foot_fwd_r_raw[0] + cy_c * foot_fwd_r_raw[1]]
        )

        torso_up_raw = _unit3(0.5 * (k_filt[16] + k_filt[17]) - k_filt[0])
        if abs(yaw_corr) > 1e-5:
            torso_up_raw = R_yc @ torso_up_raw
        torso_up_t = _soft_upright(torso_up_raw, max_tilt_deg=14.0)
        pel_z_obs = float(np.clip(k_filt[0, 2] * self._leg_scale, self.ucfg.min_pelvis_z_m, self.ucfg.max_pelvis_z_m))
        pel_z_nom = float(
            np.clip(self.geom.nominal_pelvis_height_m - 0.03, self.ucfg.min_pelvis_z_m, self.ucfg.max_pelvis_z_m)
        )
        pel_z_t = o_lower * pel_z_obs + (1.0 - o_lower) * pel_z_nom
        f_swing_z = np.array(
            [
                self.ucfg.swing_z_soft_cap_m
                * math.tanh(max(0.0, l_fz * self._leg_scale) / max(self.ucfg.swing_z_soft_cap_m, 0.02)),
                self.ucfg.swing_z_soft_cap_m
                * math.tanh(max(0.0, r_fz * self._leg_scale) / max(self.ucfg.swing_z_soft_cap_m, 0.02)),
            ],
            dtype=np.float64,
        )

        q_work = self._q_curr.copy()
        if is_first:
            q_work[0:2] = 0.0
            q_work[2] = pel_z_t
            q_work[3:7] = [math.cos(0.5 * pel_yaw), 0.0, 0.0, math.sin(0.5 * pel_yaw)]
            q_work[7 : 7 + self.n_dof] = self.q_stand_xml
            self._q_prev = q_work.copy()
            self._q_prev2 = q_work.copy()

        self.data.qpos[:] = q_work
        mj.mj_fwdPosition(self.model, self.data)
        if not self._anchor_init:
            for s, bid in enumerate((self.b_lfoot, self.b_rfoot)):
                R = self.data.xmat[bid].reshape(3, 3)
                self._stance_anchor_xy[s] = (self.data.xpos[bid] + R @ self.sole_center)[:2]
            self._anchor_init = True
        else:
            for s, bid in enumerate((self.b_lfoot, self.b_rfoot)):
                cs = c_l if s == 0 else c_r
                R = self.data.xmat[bid].reshape(3, 3)
                cur_xy = (self.data.xpos[bid] + R @ self.sole_center)[:2]
                blend = max(0.02, 1.0 - cs)
                self._stance_anchor_xy[s] = (1.0 - blend) * self._stance_anchor_xy[s] + blend * cur_xy

        pel_xy_target = self._q_curr[:2] + pel_vel_xy * dt
        n_iters = self.cfg.init_iters if is_first else self.cfg.n_iters
        uc = self.ucfg
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        e_prev_dq = np.zeros(self.nv, dtype=np.float64)
        e_prev2_dq = np.zeros(self.nv, dtype=np.float64)
        dq_tmp_full = np.zeros(self.nv_full, dtype=np.float64)
        dq_last_full = np.zeros(self.nv_full, dtype=np.float64)

        for it in range(n_iters):
            self.data.qpos[:] = q_work
            mj.mj_fwdPosition(self.model, self.data)
            mj.mj_comPos(self.model, self.data)

            if not is_first:
                mj.mj_differentiatePos(self.model, dq_tmp_full, 1.0, self._q_prev, q_work)
                e_prev_dq[:] = dq_tmp_full[: self.nv]
                mj.mj_differentiatePos(self.model, dq_last_full, 1.0, self._q_prev2, self._q_prev)
                e_prev2_dq[:] = e_prev_dq - self.cfg.acc_momentum_gamma * dq_last_full[: self.nv]
                # Keep planar root XY strictly non-oscillatory (zero overshoot momentum)
                e_prev2_dq[:2] = e_prev_dq[:2]

            rows_J = []
            rows_r = []

            def _push(w_sqrt: float, r: np.ndarray, J: np.ndarray) -> None:
                if w_sqrt <= 1e-6:
                    return
                rows_r.append(w_sqrt * np.atleast_1d(r))
                rows_J.append(w_sqrt * np.atleast_2d(J))

            # 1) Well-conditioned position-scaled arm link direction residuals (matches U2)
            for b_sh, b_el, u_tgt, f_tgt, o_u, o_f in (
                (self.b_lsh, self.b_lel, l_uarm_t, l_farm_t, o_l_uarm, o_l_farm),
                (self.b_rsh, self.b_rel, r_uarm_t, r_farm_t, o_r_uarm, o_r_farm),
            ):
                p_sh = self.data.xpos[b_sh]
                p_el = self.data.xpos[b_el]
                R_el = self.data.xmat[b_el].reshape(3, 3)
                p_wr = p_el + R_el @ self.wrist_local

                J_sh = self._jac_body_pos(b_sh)
                J_el = self._jac_body_pos(b_el)
                J_wr = self._jac_point(b_el, p_wr)

                _push(
                    math.sqrt(uc.w_upper_dir * o_u),
                    (p_el - p_sh) - self.geom.upper_arm_length_m * u_tgt,
                    J_el - J_sh,
                )
                _push(
                    math.sqrt(uc.w_upper_dir * 1.15 * o_f),
                    (p_wr - p_el) - self.geom.forearm_length_m * f_tgt,
                    J_wr - J_el,
                )

            # 2) Observability-weighted relative ankle targets
            p_pel = self.data.xpos[self.b_pelvis]
            J_pel = self._jac_body_pos(self.b_pelvis)
            for bid, a_rel_t, o_lg in ((self.b_lfoot, l_ank_rel, o_l_leg), (self.b_rfoot, r_ank_rel, o_r_leg)):
                if o_lg > 1e-3:
                    p_f = self.data.xpos[bid]
                    J_f = self._jac_body_pos(bid)
                    _push(math.sqrt(uc.w_lower_rel * o_lg), (p_f - p_pel) - a_rel_t, J_f - J_pel)

            # 3) Pelvis travel, height, heading, and torso orientation
            _push(math.sqrt(self.cfg.w_travel_step), q_work[:2] - pel_xy_target, np.eye(2, self.nv))
            j_pz = np.zeros((1, self.nv), dtype=np.float64)
            j_pz[0, 2] = 1.0
            _push(math.sqrt(uc.w_pelvis_z), np.array([q_work[2] - pel_z_t]), j_pz)

            R_pel = self.data.xmat[self.b_pelvis].reshape(3, 3)
            J_pel_r = self._jac_body_rot(self.b_pelvis)
            px_cur = R_pel[:, 0]
            px_tgt = np.array([math.cos(pel_yaw), math.sin(pel_yaw), 0.0], dtype=np.float64)
            skew_px = np.array(
                [[0.0, px_cur[2], -px_cur[1]], [-px_cur[2], 0.0, px_cur[0]], [px_cur[1], -px_cur[0], 0.0]]
            )
            _push(math.sqrt(uc.w_pelvis_yaw), (px_cur - px_tgt)[:2], (skew_px @ J_pel_r)[:2])

            R_tor = self.data.xmat[self.b_torso].reshape(3, 3)
            J_tor_r = self._jac_body_rot(self.b_torso)
            tz_cur = R_tor[:, 2]
            skew_tz = np.array(
                [[0.0, tz_cur[2], -tz_cur[1]], [-tz_cur[2], 0.0, tz_cur[0]], [tz_cur[1], -tz_cur[0], 0.0]]
            )
            _push(math.sqrt(uc.w_torso_up), tz_cur - torso_up_t, skew_tz @ J_tor_r)
            tx_cur = R_tor[:, 0]
            tx_tgt = np.array([math.cos(torso_yaw), math.sin(torso_yaw), 0.0], dtype=np.float64)
            skew_tx = np.array(
                [[0.0, tx_cur[2], -tx_cur[1]], [-tx_cur[2], 0.0, tx_cur[0]], [tx_cur[1], -tx_cur[0], 0.0]]
            )
            _push(math.sqrt(uc.w_torso_yaw), (tx_cur - tx_tgt)[:2], (skew_tx @ J_tor_r)[:2])

            # 4) Sole zero-penetration, stance flat, swing clearance, Huber stance anchor, unobserved home
            foot_centers_xy = []
            foot_J_sc = []
            foot_cw_xy = []
            for s, bid in enumerate((self.b_lfoot, self.b_rfoot)):
                cs = c_l if s == 0 else c_r
                R_f = self.data.xmat[bid].reshape(3, 3)
                p_f = self.data.xpos[bid]
                sc_w = p_f + R_f @ self.sole_center
                J_sc = self._jac_point(bid, sc_w)
                foot_centers_xy.append(sc_w[:2])
                foot_J_sc.append(J_sc[:2])
                cw = p_f[None, :] + (self.sole_corners @ R_f.T)
                foot_cw_xy.append(cw[:, :2])
                min_ci = int(np.argmin(cw[:, 2]))

                for ci in range(len(self.sole_corners)):
                    if cw[ci, 2] < 0.0:
                        Jc = self._jac_point(bid, cw[ci])
                        _push(math.sqrt(uc.w_pen), np.array([cw[ci, 2]]), Jc[2:3])

                J_min = self._jac_point(bid, cw[min_ci])
                if cs > 0.15:
                    _push(math.sqrt(uc.w_stance_z * cs), np.array([cw[min_ci, 2] - uc.stance_z_target_m]), J_min[2:3])
                    fz_cur = R_f[:, 2]
                    J_fr = self._jac_body_rot(bid)
                    skew_fz = np.array(
                        [[0.0, fz_cur[2], -fz_cur[1]], [-fz_cur[2], 0.0, fz_cur[0]], [fz_cur[1], -fz_cur[0], 0.0]]
                    )
                    _push(math.sqrt(uc.w_stance_flat * cs), (fz_cur - z_axis)[:2], (skew_fz @ J_fr)[:2])
                    if self.cfg.use_stance_anchor and o_legs_pair[s] > 1e-3:
                        r_sl = sc_w[:2] - self._stance_anchor_xy[s]
                        w_anc = self.cfg.w_anchor_slip * cs * o_legs_pair[s]
                        if uc.slip_huber_delta_m > 0.0:
                            rn = float(np.linalg.norm(r_sl))
                            w_anc *= min(1.0, uc.slip_huber_delta_m / max(rn, 1e-6))
                        _push(math.sqrt(w_anc), r_sl, J_sc[:2])
                if cs < 0.85 and o_legs_pair[s] > 1e-3:
                    _push(
                        math.sqrt(uc.w_swing_z * (1.0 - cs) * o_legs_pair[s]),
                        np.array([cw[min_ci, 2] - f_swing_z[s]]),
                        J_min[2:3],
                    )

                fx_cur = R_f[:, 0]
                fx_obs = foot_fwd_l if s == 0 else foot_fwd_r
                pel_fwd_2d = np.array([math.cos(pel_yaw), math.sin(pel_yaw)], dtype=np.float64)
                fx_tgt = _unit3(
                    np.array(
                        [
                            o_legs_pair[s] * fx_obs[0] + (1.0 - o_legs_pair[s]) * pel_fwd_2d[0],
                            o_legs_pair[s] * fx_obs[1] + (1.0 - o_legs_pair[s]) * pel_fwd_2d[1],
                            0.0,
                        ]
                    )
                )[:2]
                J_fr_y = self._jac_body_rot(bid)
                skew_fx = np.array(
                    [[0.0, fx_cur[2], -fx_cur[1]], [-fx_cur[2], 0.0, fx_cur[0]], [fx_cur[1], -fx_cur[0], 0.0]]
                )
                _push(math.sqrt(uc.w_foot_yaw), fx_cur[:2] - fx_tgt, (skew_fx @ J_fr_y)[:2])

                unobs_s = 1.0 - o_legs_pair[s]
                if self.cfg.use_observability_map and unobs_s > 0.05:
                    lat_sign = 1.0 if s == 0 else -1.0
                    lat_vec = np.array([-math.sin(pel_yaw), math.cos(pel_yaw)], dtype=np.float64)
                    home_xy = q_work[:2] + (lat_sign * self.cfg.nominal_stance_half_width_m) * lat_vec
                    J_rel_h = J_sc[:2].copy()
                    J_rel_h[:, :2] -= np.eye(2)
                    _push(math.sqrt(self.cfg.w_unobs_foot_home * (unobs_s ** 2)), sc_w[:2] - home_xy, J_rel_h)

            # 5) Exact relative CoM-over-support balance (J_com - J_sup) with C1 smoothstep envelope
            # and observed human-velocity DCM margin (eliminates unstable _com_vel self-feedback).
            c_max = max(c_l, c_r)
            if self.cfg.use_dcm_balance and c_max > 0.10:
                mj.mj_jacSubtreeCom(self.model, self.data, self._jcom_buf, self.b_root)
                J_com = self._jcom_buf[:2, : self.nv].copy()
                com_xy = self.data.subtree_com[self.b_root, :2].copy()

                w_tot = c_l + c_r
                p_sup_mean = (c_l * foot_centers_xy[0] + c_r * foot_centers_xy[1]) / w_tot
                J_sup_mean = (c_l * foot_J_sc[0] + c_r * foot_J_sc[1]) / w_tot
                J_rel_com = J_com - J_sup_mean

                ch, sh = math.cos(pel_yaw), math.sin(pel_yaw)
                R2 = np.array([[ch, -sh], [sh, ch]], dtype=np.float64)
                c0_loc = (foot_cw_xy[0] - p_sup_mean[None, :]) @ R2
                c1_loc = (foot_cw_xy[1] - p_sup_mean[None, :]) @ R2
                lo0_f0 = float(c0_loc[:, 0].min()) + uc.com_heel_margin_m
                hi0_f0 = float(c0_loc[:, 0].max()) - uc.com_toe_margin_m
                lo1_f0 = float(c0_loc[:, 1].min()) + uc.com_lat_margin_m
                hi1_f0 = float(c0_loc[:, 1].max()) - uc.com_lat_margin_m
                lo0_f1 = float(c1_loc[:, 0].min()) + uc.com_heel_margin_m
                hi0_f1 = float(c1_loc[:, 0].max()) - uc.com_toe_margin_m
                lo1_f1 = float(c1_loc[:, 1].min()) + uc.com_lat_margin_m
                hi1_f1 = float(c1_loc[:, 1].max()) - uc.com_lat_margin_m

                c0p, c1p = c_l ** 4, c_r ** 4
                a0 = c0p / max(c0p + c1p, 1e-12)
                a1 = 1.0 - a0
                beta = _smoothstep(uc.support_hull_beta_lo, uc.support_hull_beta_hi, min(c_l, c_r))
                single_deg = 1.0 - beta
                lo0 = (1.0 - beta) * (a0 * lo0_f0 + a1 * lo0_f1) + beta * min(lo0_f0, lo0_f1)
                hi0 = (1.0 - beta) * (a0 * hi0_f0 + a1 * hi0_f1) + beta * max(hi0_f0, hi0_f1)
                lo1 = (1.0 - beta) * (a0 * lo1_f0 + a1 * lo1_f1) + beta * min(lo1_f0, lo1_f1)
                hi1 = (1.0 - beta) * (a0 * hi1_f0 + a1 * hi1_f1) + beta * max(hi1_f0, hi1_f1)
                if lo0 > hi0:
                    lo0 = hi0 = 0.5 * (lo0 + hi0)
                if lo1 > hi1:
                    lo1 = hi1 = 0.5 * (lo1 + hi1)

                v_spd = float(np.linalg.norm(pel_vel_xy))
                if uc.dcm_cap_m > 0.0 and single_deg > 0.15 and v_spd > 1e-3:
                    s_d = single_deg / self._omega_lipm
                    dl_x = float(pel_vel_xy[0]) * s_d
                    dl_y = float(pel_vel_xy[1]) * s_d
                    dn = math.hypot(dl_x, dl_y)
                    if dn > uc.dcm_cap_m:
                        dl_x *= uc.dcm_cap_m / dn
                        dl_y *= uc.dcm_cap_m / dn
                    d0 = ch * dl_x + sh * dl_y
                    d1 = -sh * dl_x + ch * dl_y
                    cr, pr = float(uc.dcm_catch_ratio), float(uc.dcm_push_ratio)
                    lo0 += min(0.0, -cr * d0) + min(0.0, pr * d0)
                    hi0 += max(0.0, -cr * d0) + max(0.0, pr * d0)
                    lo1 += min(0.0, -cr * d1) + min(0.0, pr * d1)
                    hi1 += max(0.0, -cr * d1) + max(0.0, pr * d1)

                dx_c = float(com_xy[0] - p_sup_mean[0])
                dy_c = float(com_xy[1] - p_sup_mean[1])
                cl0 = ch * dx_c + sh * dy_c
                cl1 = -sh * dx_c + ch * dy_c
                e0 = cl0 - min(max(cl0, lo0), hi0)
                e1 = cl1 - min(max(cl1, lo1), hi1)
                if math.hypot(e0, e1) > 1e-4:
                    _push(
                        math.sqrt(self.cfg.w_dcm_hull * c_max),
                        np.array([ch * e0 - sh * e1, sh * e0 + ch * e1], dtype=np.float64),
                        J_rel_com,
                    )
                _push(
                    math.sqrt(uc.w_com_soft * c_max),
                    np.array(
                        [
                            dx_c - uc.com_forward_bias_m * ch,
                            dy_c - uc.com_forward_bias_m * sh,
                        ],
                        dtype=np.float64,
                    ),
                    J_rel_com,
                )

            # 5b) Geometry-native MuJoCo self-collision barrier
            if self._self_coll_groups and (not is_first or it >= 2):
                for j_sc_row, r_sc_val in compute_self_collision_residuals(
                    self.model,
                    self.data,
                    self._self_coll_groups,
                    uc.self_collision_margin_m,
                    self.nv,
                    self._jp_buf,
                    self._jp2_buf,
                    self._fromto_buf,
                ):
                    d_cur = r_sc_val + uc.self_collision_margin_m
                    w_sc = uc.w_self_coll * (
                        1.0 + 4.0 * max(0.0, -d_cur / max(uc.self_collision_margin_m, 1e-3))
                    )
                    _push(math.sqrt(w_sc), np.array([r_sc_val]), j_sc_row[None, :])

            # 6) Knee/elbow singularity guards + joint limits + continuous Bayesian MAP postural prior
            q_j = q_work[7 : 7 + self.n_dof]
            for ki in self.knee_idx:
                if q_j[ki] < uc.min_knee_flex_rad:
                    jk = np.zeros((1, self.nv), dtype=np.float64)
                    jk[0, 6 + ki] = 1.0
                    _push(math.sqrt(uc.w_knee_flex), np.array([q_j[ki] - uc.min_knee_flex_rad]), jk)
            for ei in self.elbow_idx:
                # Keep elbow slightly bent (<= -0.10 rad) to prevent straight-arm singularity lock
                if self.pos_lo[ei] < -0.10 and q_j[ei] > -0.10:
                    je = np.zeros((1, self.nv), dtype=np.float64)
                    je[0, 6 + ei] = 1.0
                    _push(math.sqrt(uc.w_knee_flex * 0.4), np.array([q_j[ei] + 0.10]), je)
            viol = np.maximum(0.0, q_j - self.pos_hi) + np.minimum(0.0, q_j - self.pos_lo)
            if np.any(viol != 0.0):
                nz = np.flatnonzero(viol)
                Jl = np.zeros((len(nz), self.nv), dtype=np.float64)
                Jl[np.arange(len(nz)), 6 + nz] = 1.0
                _push(math.sqrt(uc.w_limit), viol[nz], Jl)

            w_prior_j = np.full(self.n_dof, uc.w_prior_base, dtype=np.float64)
            if self.cfg.use_observability_map:
                for j_i, g in enumerate(self.joint_groups):
                    if g == "left_leg":
                        w_prior_j[j_i] += ((1.0 - o_l_leg) ** 2) * self.cfg.w_prior_unobs_leg
                    elif g == "right_leg":
                        w_prior_j[j_i] += ((1.0 - o_r_leg) ** 2) * self.cfg.w_prior_unobs_leg
                    elif g == "left_arm":
                        w_prior_j[j_i] += ((1.0 - 0.5 * (o_l_uarm + o_l_farm)) ** 2) * self.cfg.w_prior_unobs_arm
                    elif g == "right_arm":
                        w_prior_j[j_i] += ((1.0 - 0.5 * (o_r_uarm + o_r_farm)) ** 2) * self.cfg.w_prior_unobs_arm
                    elif "waist" in g:
                        w_prior_j[j_i] += ((1.0 - obs["torso"]) ** 2) * self.cfg.w_prior_unobs_waist
            w_prior_sqrt = np.sqrt(w_prior_j)
            Jp = np.zeros((self.n_dof, self.nv), dtype=np.float64)
            Jp[np.arange(self.n_dof), 6 + np.arange(self.n_dof)] = w_prior_sqrt
            rows_r.append(w_prior_sqrt * (q_j - self.q_stand_xml))
            rows_J.append(Jp)

            J_all = np.vstack(rows_J)
            r_all = np.concatenate(rows_r)
            H = J_all.T @ J_all
            g = J_all.T @ r_all

            if not is_first:
                wv = self.w_vel_vec / (dt * dt)
                wv[:2] = 0.0
                H[np.arange(self.nv), np.arange(self.nv)] += wv
                g += wv * e_prev_dq
                if self.cfg.use_acc_damping:
                    wa = self.w_acc_vec / (dt * dt)
                    H[np.arange(self.nv), np.arange(self.nv)] += wa
                    g += wa * e_prev2_dq

            H[np.arange(self.nv), np.arange(self.nv)] += self.cfg.lm_damping
            step_dq = np.linalg.solve(H, -g)
            sn = float(np.linalg.norm(step_dq))
            if sn > uc.max_step_norm_per_frame:
                step_dq *= uc.max_step_norm_per_frame / sn

            dq_full = np.zeros(self.nv_full, dtype=np.float64)
            dq_full[: self.nv] = step_dq
            mj.mj_integratePos(self.model, q_work, dq_full, 1.0)
            q_work[7 : 7 + self.n_dof] = np.clip(q_work[7 : 7 + self.n_dof], self.pos_lo, self.pos_hi)

        # Escape flipped-shoulder local minima: if an observable arm has large residual, test a
        # quick neutral-branch restart on that arm's DoFs only and keep strictly lower error.
        self.data.qpos[:] = q_work
        mj.mj_fwdPosition(self.model, self.data)
        for arm_idxs, b_sh, b_el, u_tgt, f_tgt, o_arm in (
            (self.l_arm_idx, self.b_lsh, self.b_lel, l_uarm_t, l_farm_t, min(o_l_uarm, o_l_farm)),
            (self.r_arm_idx, self.b_rsh, self.b_rel, r_uarm_t, r_farm_t, min(o_r_uarm, o_r_farm)),
        ):
            if not arm_idxs or o_arm < 0.5:
                continue
            p_sh = self.data.xpos[b_sh]
            p_el = self.data.xpos[b_el]
            p_wr = p_el + self.data.xmat[b_el].reshape(3, 3) @ self.wrist_local
            err_cur = float(
                np.linalg.norm((p_el - p_sh) - self.geom.upper_arm_length_m * u_tgt)
                + np.linalg.norm((p_wr - p_el) - self.geom.forearm_length_m * f_tgt)
            )
            if err_cur <= 0.14:
                continue
            q_try = q_work.copy()
            q_try[[7 + i for i in arm_idxs]] = self.q_stand_xml[arm_idxs]
            cols = [6 + i for i in arm_idxs]
            for _ in range(5):
                self.data.qpos[:] = q_try
                mj.mj_fwdPosition(self.model, self.data)
                p_sh = self.data.xpos[b_sh]
                p_el = self.data.xpos[b_el]
                p_wr = p_el + self.data.xmat[b_el].reshape(3, 3) @ self.wrist_local
                J_sh = self._jac_body_pos(b_sh)[:, cols]
                J_el = self._jac_body_pos(b_el)[:, cols]
                J_wr = self._jac_point(b_el, p_wr)[:, cols]
                Ja = np.vstack([J_el - J_sh, 1.15 * (J_wr - J_el)])
                ra = np.concatenate([
                    (p_el - p_sh) - self.geom.upper_arm_length_m * u_tgt,
                    1.15 * ((p_wr - p_el) - self.geom.forearm_length_m * f_tgt),
                ])
                Ha = Ja.T @ Ja + 0.02 * np.eye(len(cols))
                ga = Ja.T @ ra + 0.002 * (q_try[[7 + i for i in arm_idxs]] - self.q_stand_xml[arm_idxs])
                da = np.linalg.solve(Ha, -ga)
                dn_a = float(np.linalg.norm(da))
                if dn_a > 0.6:
                    da *= 0.6 / dn_a
                for loc_i, j_i in enumerate(arm_idxs):
                    q_try[7 + j_i] = float(np.clip(q_try[7 + j_i] + da[loc_i], self.pos_lo[j_i], self.pos_hi[j_i]))
            self.data.qpos[:] = q_try
            mj.mj_fwdPosition(self.model, self.data)
            p_sh = self.data.xpos[b_sh]
            p_el = self.data.xpos[b_el]
            p_wr = p_el + self.data.xmat[b_el].reshape(3, 3) @ self.wrist_local
            err_try = float(
                np.linalg.norm((p_el - p_sh) - self.geom.upper_arm_length_m * u_tgt)
                + np.linalg.norm((p_wr - p_el) - self.geom.forearm_length_m * f_tgt)
            )
            if err_try + 0.03 < err_cur:
                for j_i in arm_idxs:
                    q_work[7 + j_i] = q_try[7 + j_i]
            self.data.qpos[:] = q_work
            mj.mj_fwdPosition(self.model, self.data)

        if self.cfg.use_slew_clamp and not is_first:
            max_dq = self.vel_max * self.cfg.max_joint_vel_scale * dt
            dq_j = np.clip(q_work[7 : 7 + self.n_dof] - self._q_curr[7 : 7 + self.n_dof], -max_dq, max_dq)
            q_work[7 : 7 + self.n_dof] = np.clip(self._q_curr[7 : 7 + self.n_dof] + dq_j, self.pos_lo, self.pos_hi)
            # Hard planar root speed ceiling prevents runaway drift under monocular noise
            dxy = q_work[:2] - self._q_curr[:2]
            dxy_n = float(np.linalg.norm(dxy))
            max_dxy = self.cfg.max_planar_speed_m_s * dt
            if dxy_n > max_dxy:
                q_work[:2] = self._q_curr[:2] + dxy * (max_dxy / dxy_n)

        self._enforce_floor_lift(q_work)
        mj.mj_comPos(self.model, self.data)
        com_now = self.data.subtree_com[self.b_root, :2].copy()
        if self._com_prev is not None:
            v_com_raw = (com_now - self._com_prev) / dt
            self._com_vel = 0.60 * self._com_vel + 0.40 * v_com_raw
        self._com_prev = com_now

        qd_xml = (
            np.zeros(self.n_dof, dtype=np.float64)
            if is_first
            else (q_work[7 : 7 + self.n_dof] - self._q_curr[7 : 7 + self.n_dof]) / dt
        )
        self._q_prev2 = self._q_prev.copy()
        self._q_prev = self._q_curr.copy()
        self._q_curr = q_work.copy()

        sf, qpos_out = self._finalize_sonic_frame(q_work, qd_xml, dt)
        out = CausalStepOutput(
            sonic_frame=sf,
            qpos_xml=qpos_out,
            foot_contact=self._contact_state.copy(),
            state="TRACKING",
            valid=True,
            compute_ms=(time.perf_counter() - t_start) * 1000.0,
            upper_obs=o_upper,
            lower_obs=o_lower,
        )
        self._last_output = out
        return out
