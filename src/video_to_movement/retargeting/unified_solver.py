"""Robot-agnostic unified spatio-temporal kinodynamic retargeter (U2).

Solves {root_pos(t), root_rot(t), dof_pos(t)} jointly across all frames via exact
symmetric block-pentadiagonal Cholesky Gauss-Newton (`scipy.linalg.solveh_banded`).
All robot morphology, geometry, joint limits, and weights are read exclusively from
`RobotSpec` (`config/robots/*/robot_*.yaml`) and `RetargetingConfig` (`retargeting_*.yaml`).
"""

from __future__ import annotations

import math
import time
from typing import Dict

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation, Slerp

from video_to_movement.common import (
    HumanMotionData,
    KinodynamicGeometry,
    RobotTrajectoryData,
    align_quat_hemisphere,
    compute_self_collision_residuals,
    resolve_self_collision_geom_pairs,
)

from .canonical import CanonicalMotionTargets, extract_canonical_targets
from .config import RetargetingConfig, RobotSpec, UnifiedKinodynamicConfig


_TRIU_CACHE: Dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _banded_indices(kd: int, nv: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (kd, nv)
    cached = _TRIU_CACHE.get(key)
    if cached is not None:
        return cached
    iu, ju = np.triu_indices(nv)
    diag_r = kd + iu - ju
    rows = np.arange(nv)[:, None]
    cols = np.arange(nv)[None, :]
    off1_r = kd - nv + rows - cols
    cached = (iu, ju, diag_r, off1_r, cols)
    _TRIU_CACHE[key] = cached
    return cached


def _add_block_upper(ab: np.ndarray, kd: int, nv: int, bi: int, bj: int, block: np.ndarray) -> None:
    """Accumulate nv x nv block at block coordinates (bi, bj) with bi <= bj into LAPACK upper-banded `ab`."""
    iu, ju, diag_r, off1_r, cols = _banded_indices(kd, nv)
    c0 = bj * nv
    if bi == bj:
        ab[diag_r, c0 + ju] += block[iu, ju]
    elif bj == bi + 1:
        ab[off1_r, c0 + cols] += block
    else:
        shift = (bi - bj + 1) * nv
        ab[off1_r + shift, c0 + cols] += block


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def _soft_upright_target(torso_up: np.ndarray, w_biped: float, max_tilt_deg: float = 14.0) -> np.ndarray:
    """Smoothly blend human torso_up toward world +Z with tanh tilt ceiling."""
    tz = float(torso_up[2])
    if tz > 1.0:
        tz = 1.0
    elif tz < -1.0:
        tz = -1.0
    tilt = math.acos(tz)
    max_rad = math.radians(max_tilt_deg)
    eff_tilt = w_biped * max_rad * math.tanh(tilt / max(max_rad, 1e-6))
    if eff_tilt < 1e-4 or tilt < 1e-5:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hx = float(torso_up[0])
    hy = float(torso_up[1])
    hn = math.hypot(hx, hy)
    if hn < 1e-6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    s = math.sin(eff_tilt) / hn
    return np.array([hx * s, hy * s, math.cos(eff_tilt)], dtype=np.float64)


def _compute_effective_bounds(
    spec: RobotSpec,
    ucfg: UnifiedKinodynamicConfig,
) -> tuple[np.ndarray, np.ndarray]:
    lo_raw, hi_raw = spec.pos_limits_rad
    pos_min = np.asarray(lo_raw, dtype=np.float64)
    pos_max = np.asarray(hi_raw, dtype=np.float64)
    margin = np.minimum(ucfg.joint_limit_margin_rad, 0.1 * (pos_max - pos_min))
    return pos_min + margin, pos_max - margin


def _resample_trajectory_lie(
    q_seq: np.ndarray,
    src_fps: float,
    dst_fps: float,
    model: mj.MjModel,
    pos_lo: np.ndarray,
    pos_hi: np.ndarray,
    joint_names: list[str],
    robot_name: str,
    geom: KinodynamicGeometry,
    floor_lift_m: float,
    metadata: Dict[str, object],
) -> RobotTrajectoryData:
    """Resample solved trajectory to output_fps via cubic spline + SLERP with exact FK floor check."""
    t_src = q_seq.shape[0]
    n_dof = len(joint_names)
    if t_src == 1:
        t_dst = 1
        rp_dst = q_seq[:, :3].copy()
        rr_dst = align_quat_hemisphere(
            np.column_stack([q_seq[:, 4], q_seq[:, 5], q_seq[:, 6], q_seq[:, 3]])
        )
        dof_dst = np.clip(q_seq[:, 7 : 7 + n_dof].copy(), pos_lo, pos_hi)
    else:
        dur = (t_src - 1) / max(src_fps, 1.0)
        t_dst = max(2, int(round(dur * dst_fps)) + 1)
        ts_src = np.linspace(0.0, dur, t_src)
        ts_dst = np.linspace(0.0, dur, t_dst)

        q_xyzw = align_quat_hemisphere(
            np.column_stack([q_seq[:, 4], q_seq[:, 5], q_seq[:, 6], q_seq[:, 3]])
        )
        slerp = Slerp(ts_src, Rotation.from_quat(q_xyzw))
        rr_dst = align_quat_hemisphere(slerp(ts_dst).as_quat())
        rp_dst = CubicSpline(ts_src, q_seq[:, :3], axis=0)(ts_dst)
        dof_dst = np.clip(CubicSpline(ts_src, q_seq[:, 7 : 7 + n_dof], axis=0)(ts_dst), pos_lo, pos_hi)

    data = mj.MjData(model)
    l_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, geom.foot_bodies[0])
    r_bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, geom.foot_bodies[1])
    corners_local = np.asarray(geom.sole_corners_local_m, dtype=np.float64)
    com_dst = np.zeros((t_dst, 3), dtype=np.float64)
    fc_dst = np.zeros((t_dst, 2), dtype=np.float32)

    for t in range(t_dst):
        data.qpos[:] = 0.0
        data.qpos[:3] = rp_dst[t]
        qx, qy, qz, qw = rr_dst[t]
        data.qpos[3:7] = [qw, qx, qy, qz]
        data.qpos[7 : 7 + n_dof] = dof_dst[t]
        mj.mj_fwdPosition(model, data)

        min_z = 1e9
        for s, bid in enumerate((l_bid, r_bid)):
            R = data.xmat[bid].reshape(3, 3)
            cw = data.xpos[bid][None, :] + (corners_local @ R.T)
            mz = float(np.min(cw[:, 2]))
            min_z = min(min_z, mz)
            if mz <= 0.012:
                fc_dst[t, s] = 1.0
        if min_z < floor_lift_m:
            rp_dst[t, 2] += floor_lift_m - min_z
            data.qpos[2] = rp_dst[t, 2]
            mj.mj_fwdPosition(model, data)
        mj.mj_comPos(model, data)
        com_dst[t] = data.subtree_com[0].copy()

    dt = 1.0 / dst_fps
    if t_dst >= 2:
        dq = np.gradient(dof_dst, dt, axis=0)
        ddq = np.gradient(dq, dt, axis=0)
    else:
        dq = np.zeros_like(dof_dst)
        ddq = np.zeros_like(dof_dst)

    return RobotTrajectoryData(
        robot_name=robot_name,
        fps=dst_fps,
        root_pos=rp_dst,
        root_rot=rr_dst,
        dof_pos=dof_dst,
        dof_vel=dq,
        dof_acc=ddq,
        joint_names=list(joint_names),
        quat_order="xyzw",
        foot_contact=fc_dst,
        com_pos=com_dst,
        metadata=metadata,
    )


class UnifiedKinodynamicRetargeter:
    """Robot-agnostic unified spatio-temporal kinodynamic retargeter (U2)."""

    def __init__(self, robot_spec: RobotSpec, cfg: RetargetingConfig) -> None:
        if robot_spec.kinodynamic_geometry is None:
            raise ValueError(
                f"UnifiedKinodynamicRetargeter requires morphology.arm_geometry and "
                f"morphology.foot_geometry in robot config for '{robot_spec.name}'."
            )
        self.robot_spec = robot_spec
        self.cfg = cfg
        self.ucfg = cfg.unified
        self.geom = robot_spec.kinodynamic_geometry
        self.model = mj.MjModel.from_xml_path(str(robot_spec.mjcf_xml))

        # Validate active body joints match RobotSpec xml_order prefix
        all_joint_names = [
            mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            for i in range(6, self.model.nv)
        ]
        n_body = len(robot_spec.xml_order)
        if all_joint_names[:n_body] != list(robot_spec.xml_order):
            raise ValueError(
                f"MJCF joint prefix {all_joint_names[:n_body]} does not match "
                f"robot_spec.xml_order {robot_spec.xml_order}"
            )

    def retarget(self, motion: HumanMotionData) -> RobotTrajectoryData:
        """Retarget SMPL-24 HumanMotionData into a 50 Hz kinodynamically feasible trajectory."""
        targets = extract_canonical_targets(
            motion,
            nominal_leg_length_m=self.geom.nominal_leg_length_m,
            cfg=self.ucfg,
        )
        return self._solve(targets, source_metadata=motion.metadata)

    def _solve(
        self,
        targets: CanonicalMotionTargets,
        *,
        source_metadata: dict | None = None,
    ) -> RobotTrajectoryData:
        t_start = time.perf_counter()
        spec = self.robot_spec
        ucfg = self.ucfg
        geom = self.geom
        model = self.model
        data = mj.MjData(model)

        pos_lo, pos_hi = _compute_effective_bounds(spec, ucfg)
        nv_full = int(model.nv)
        nq_full = int(model.nq)
        n_dof = len(spec.xml_order)
        nv = 6 + n_dof
        T = targets.t_len
        dt = 1.0 / max(targets.fps, 1.0)
        kd = 2 * nv

        def _req_body(name: str) -> int:
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"Body '{name}' from robot config not found in {spec.mjcf_xml}")
            return int(bid)

        b_pelvis = _req_body(geom.pelvis_body)
        b_torso = _req_body(geom.torso_body)
        b_lsh = _req_body(geom.shoulder_bodies[0])
        b_rsh = _req_body(geom.shoulder_bodies[1])
        b_lel = _req_body(geom.elbow_bodies[0])
        b_rel = _req_body(geom.elbow_bodies[1])
        b_lfoot = _req_body(geom.foot_bodies[0])
        b_rfoot = _req_body(geom.foot_bodies[1])
        b_root = int(model.body_rootid[b_pelvis])

        wrist_local = np.asarray(geom.wrist_offset_local_m, dtype=np.float64)
        sole_center_local = np.asarray(geom.sole_center_local_m, dtype=np.float64)
        sole_corners_local = np.asarray(geom.sole_corners_local_m, dtype=np.float64)
        neu_ank_l = np.asarray(geom.neutral_ankle_rel_left_m, dtype=np.float64)
        neu_ank_r = np.asarray(geom.neutral_ankle_rel_right_m, dtype=np.float64)

        knee_indices = {
            spec.xml_order.index(kn)
            for kn in ucfg.knee_joints
            if kn in spec.xml_order
        }
        q_default = np.array(
            [float(spec.default_standing_dof_pos.get(j, 0.0)) for j in spec.xml_order],
            dtype=np.float64,
        )

        # Initialize trajectory cleanly from macro velocity + pelvis heading + neutral stand pose
        q_seq = np.zeros((T, nq_full), dtype=np.float64)
        p_init = np.zeros((T, 3), dtype=np.float64)
        if T > 1:
            p_init[1:, :2] = np.cumsum(targets.macro_vel_xy * dt, axis=0)
        p_init[:, 2] = geom.nominal_pelvis_height_m
        for t in range(T):
            q_seq[t, :3] = p_init[t]
            yaw = float(targets.pelvis_yaw[t])
            q_seq[t, 3:7] = [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]
            q_seq[t, 7 : 7 + n_dof] = q_default

        jp1 = np.zeros((3, nv_full), dtype=np.float64)
        jp2 = np.zeros((3, nv_full), dtype=np.float64)
        jr1 = np.zeros((3, nv_full), dtype=np.float64)
        j_com = np.zeros((3, nv_full), dtype=np.float64)
        j_pel_p = np.zeros((3, nv_full), dtype=np.float64)
        j_pel_r = np.zeros((3, nv_full), dtype=np.float64)
        j_tor_r = np.zeros((3, nv_full), dtype=np.float64)
        j_c = np.zeros((3, nv_full), dtype=np.float64)

        # Assign temporal smoothness weights by configured joint group (robot-agnostic!)
        # Planar root XY uses acceleration-only smoothing (zero viscous velocity drag)
        vel_w_diag = np.empty(nv, dtype=np.float64)
        acc_w_diag = np.empty(nv, dtype=np.float64)
        vel_w_diag[:2] = 0.0
        vel_w_diag[2] = ucfg.w_vel_root
        vel_w_diag[3:6] = ucfg.w_vel_root * 2.5
        acc_w_diag[:2] = ucfg.w_acc_root_xy
        acc_w_diag[2] = ucfg.w_acc_root
        acc_w_diag[3:6] = ucfg.w_acc_root * 3.0
        for j_i, joint in enumerate(spec.joints):
            col = 6 + j_i
            if "arm" in joint.group:
                vel_w_diag[col] = ucfg.w_vel_arm
                acc_w_diag[col] = ucfg.w_acc_arm
            elif "waist" in joint.group:
                vel_w_diag[col] = ucfg.w_vel_leg
                acc_w_diag[col] = ucfg.w_acc_leg * 0.8
            else:
                vel_w_diag[col] = ucfg.w_vel_leg
                acc_w_diag[col] = ucfg.w_acc_leg

        v_mac_frame = np.zeros((T, 2), dtype=np.float64)
        if T > 1:
            v_mac_frame[0] = targets.macro_vel_xy[0]
            v_mac_frame[-1] = targets.macro_vel_xy[-1]
            if T > 2:
                v_mac_frame[1:-1] = 0.5 * (targets.macro_vel_xy[:-1] + targets.macro_vel_xy[1:])
        omega_lipm = float(np.sqrt(9.81 / max(geom.nominal_pelvis_height_m, 0.30)))

        sole_xy_all = np.zeros((T, 2, 2), dtype=np.float64)
        J_sole_xy_all = np.zeros((T, 2, 2, nv), dtype=np.float64)
        lm_lam = float(ucfg.lm_damping)
        final_step_rms = 0.0
        n_corners = sole_corners_local.shape[0]
        iters_run = 0

        # Precompute loop-invariant trig, banded scatter indices, and per-frame residual buffers
        iu, ju, diag_r, off1_r, off1_c = _banded_indices(kd, nv)
        cos_py = np.cos(targets.pelvis_yaw)
        sin_py = np.sin(targets.pelvis_yaw)
        cos_ty = np.cos(targets.torso_yaw)
        sin_ty = np.sin(targets.torso_yaw)
        up_des_all = np.array(
            [_soft_upright_target(targets.torso_up[t], float(targets.w_biped[t]), 14.0) for t in range(T)],
            dtype=np.float64,
        )
        self_coll_groups = (
            resolve_self_collision_geom_pairs(model, geom.self_collision_body_pairs)
            if (ucfg.w_self_coll > 0.0 and ucfg.self_collision_margin_m > 0.0)
            else []
        )
        fromto_buf = np.zeros(6, dtype=np.float64)
        max_rows = 48 + 2 * n_corners + len(self_coll_groups)
        J_buf = np.empty((max_rows, nv), dtype=np.float64)
        r_buf = np.empty(max_rows, dtype=np.float64)
        w_buf = np.empty(max_rows, dtype=np.float64)
        diag_nv = np.arange(nv)
        knee_idx_list = sorted(knee_indices)
        foot_pairs = (
            (0, b_lfoot, targets.l_ankle_rel, neu_ank_l, neu_ank_l + sole_center_local),
            (1, b_rfoot, targets.r_ankle_rel, neu_ank_r, neu_ank_r + sole_center_local),
        )
        w_conf_edges = (
            0.5 * (targets.w_vis[:-1] * targets.w_biped[:-1] + targets.w_vis[1:] * targets.w_biped[1:])
            if T > 1
            else np.zeros(0, dtype=np.float64)
        )
        w_slip_edges = np.zeros((max(0, T - 1), 2), dtype=np.float64)
        if T > 1:
            wb_low_edge = (1.0 - targets.w_biped[:-1]) * (1.0 - targets.w_biped[1:]) * 0.85
            for s in (0, 1):
                w_slip_edges[:, s] = np.maximum(
                    targets.contact_prob[:-1, s] * targets.contact_prob[1:, s],
                    wb_low_edge,
                )

        for it in range(ucfg.n_iters):
            iters_run = it + 1
            ab = np.zeros((kd + 1, T * nv), dtype=np.float64)
            rhs = np.zeros(T * nv, dtype=np.float64)

            for t in range(T):
                data.qpos[:] = q_seq[t]
                mj.mj_fwdPosition(model, data)
                mj.mj_comPos(model, data)

                m_rows = 0

                def _push1(j_row: np.ndarray, r_val: float, w: float) -> None:
                    nonlocal m_rows
                    if w <= 1e-9:
                        return
                    J_buf[m_rows] = j_row[:nv]
                    r_buf[m_rows] = r_val
                    w_buf[m_rows] = w
                    m_rows += 1

                def _push_mat(J_mat: np.ndarray, r_vec: np.ndarray, w: float) -> None:
                    nonlocal m_rows
                    if w <= 1e-9:
                        return
                    k_r = J_mat.shape[0]
                    J_buf[m_rows : m_rows + k_r] = J_mat[:, :nv]
                    r_buf[m_rows : m_rows + k_r] = r_vec
                    w_buf[m_rows : m_rows + k_r] = w
                    m_rows += k_r

                wv = float(targets.w_vis[t])
                wb = float(targets.w_biped[t])
                w_low = wv * wb

                mj.mj_jacBody(model, data, j_pel_p, j_pel_r, b_pelvis)
                mj.mj_jacBody(model, data, None, j_tor_r, b_torso)
                R_pel = data.xmat[b_pelvis].reshape(3, 3)
                R_tor = data.xmat[b_torso].reshape(3, 3)
                p_base = data.xpos[b_pelvis]

                # 1a. Upper-body unit limb directions (root-XY invariant)
                w_arm = ucfg.w_upper_dir * wv
                for b_sh, b_el, u_ua, u_fa in (
                    (b_lsh, b_lel, targets.l_uarm_dir[t], targets.l_farm_dir[t]),
                    (b_rsh, b_rel, targets.r_uarm_dir[t], targets.r_farm_dir[t]),
                ):
                    p_sh = data.xpos[b_sh]
                    p_el = data.xpos[b_el]
                    R_el = data.xmat[b_el].reshape(3, 3)
                    p_wr = p_el + R_el @ wrist_local

                    mj.mj_jacBody(model, data, jp1, None, b_sh)
                    mj.mj_jacBody(model, data, jp2, None, b_el)
                    _push_mat(jp2 - jp1, (p_el - p_sh) - geom.upper_arm_length_m * u_ua, w_arm)

                    mj.mj_jac(model, data, jp1, None, p_wr, b_el)
                    _push_mat(jp1 - jp2, (p_wr - p_el) - geom.forearm_length_m * u_fa, w_arm * 1.15)

                # 1b. Pelvis yaw, torso yaw, torso uprightness & reachable pelvis height
                cpy, spy = float(cos_py[t]), float(sin_py[t])
                cty, sty = float(cos_ty[t]), float(sin_ty[t])

                pfx, pfy = float(R_pel[0, 0]), float(R_pel[1, 0])
                pf_n = max(math.hypot(pfx, pfy), 1e-6)
                _push1(j_pel_r[2], -((pfx * spy - pfy * cpy) / pf_n), ucfg.w_pelvis_yaw * (0.3 + 0.7 * wv))

                tfx, tfy = float(R_tor[0, 0]), float(R_tor[1, 0])
                tf_n = max(math.hypot(tfx, tfy), 1e-6)
                _push1(j_tor_r[2], -((tfx * sty - tfy * cty) / tf_n), ucfg.w_torso_yaw * (0.3 + 0.7 * wv))

                up_d = up_des_all[t]
                rz0, rz1, rz2 = float(R_tor[0, 2]), float(R_tor[1, 2]), float(R_tor[2, 2])
                _push1(j_tor_r[0], -(rz1 * float(up_d[2]) - rz2 * float(up_d[1])), ucfg.w_torso_up)
                _push1(j_tor_r[1], -(rz2 * float(up_d[0]) - rz0 * float(up_d[2])), ucfg.w_torso_up)

                pz_des = wb * float(targets.pelvis_z_target[t]) + (1.0 - wb) * geom.nominal_pelvis_height_m
                _push1(j_pel_p[2], float(p_base[2]) - pz_des, ucfg.w_pelvis_z)

                # 1c. Feet: pelvis-relative posture, exact sole non-penetration, stance Z & flatness
                R2 = np.array([[cpy, -spy], [spy, cpy]], dtype=np.float64)
                foot_cw_xy: list[np.ndarray] = []
                foot_p_sc: list[np.ndarray] = []
                foot_J_sc: list[np.ndarray] = []
                foot_c_eff: list[float] = []

                for s, bid, ank_arr, neu_rel, neu_sc in foot_pairs:
                    c_s = float(targets.contact_prob[t, s])
                    c_eff = max(c_s, (1.0 - wb) * 0.9)
                    foot_c_eff.append(c_eff)

                    p_f = data.xpos[bid]
                    R_f = data.xmat[bid].reshape(3, 3)
                    p_sc = p_f + R_f @ sole_center_local
                    mj.mj_jac(model, data, jp1, jr1, p_sc, bid)
                    sole_xy_all[t, s] = p_sc[:2]
                    J_sole_xy_all[t, s] = jp1[:2, :nv]

                    ank_rel_h = ank_arr[t]
                    w_rel = ucfg.w_lower_rel * (0.4 + 0.6 * w_low)
                    if ucfg.use_sole_center_target:
                        nx, ny, nz = float(neu_sc[0]), float(neu_sc[1]), float(neu_sc[2])
                        rel_des = np.array(
                            [
                                w_low * float(ank_rel_h[0]) + (1.0 - w_low) * (cpy * nx - spy * ny),
                                w_low * float(ank_rel_h[1]) + (1.0 - w_low) * (spy * nx + cpy * ny),
                                w_low * float(ank_rel_h[2]) + (1.0 - w_low) * nz,
                            ],
                            dtype=np.float64,
                        )
                        _push_mat(jp1 - j_pel_p, (p_sc - p_base) - rel_des, w_rel)
                    else:
                        nx, ny, nz = float(neu_rel[0]), float(neu_rel[1]), float(neu_rel[2])
                        rel_des = np.array(
                            [
                                w_low * float(ank_rel_h[0]) + (1.0 - w_low) * (cpy * nx - spy * ny),
                                w_low * float(ank_rel_h[1]) + (1.0 - w_low) * (spy * nx + cpy * ny),
                                w_low * float(ank_rel_h[2]) + (1.0 - w_low) * nz,
                            ],
                            dtype=np.float64,
                        )
                        mj.mj_jacBody(model, data, jp2, None, bid)
                        _push_mat(jp2 - j_pel_p, (p_f - p_base) - rel_des, w_rel)

                    ffx = w_low * float(targets.foot_fwd_xy[t, s, 0]) + (1.0 - w_low) * cpy
                    ffy = w_low * float(targets.foot_fwd_xy[t, s, 1]) + (1.0 - w_low) * spy
                    ff_dn = max(math.hypot(ffx, ffy), 1e-6)
                    ffx /= ff_dn
                    ffy /= ff_dn
                    fcx, fcy = float(R_f[0, 0]), float(R_f[1, 0])
                    fc_n = max(math.hypot(fcx, fcy), 1e-6)
                    _push1(jr1[2], -((fcx * ffy - fcy * ffx) / fc_n), ucfg.w_foot_yaw)

                    cw = p_f[None, :] + (sole_corners_local @ R_f.T)
                    k_low = int(np.argmin(cw[:, 2]))
                    for k in range(n_corners):
                        cz = float(cw[k, 2])
                        if cz < 0.0005:
                            mj.mj_jac(model, data, j_c, None, cw[k], bid)
                            _push1(j_c[2], cz - 0.0005, ucfg.w_pen)

                    mj.mj_jac(model, data, j_c, None, cw[k_low], bid)
                    if c_eff > 0.05:
                        _push1(j_c[2], float(cw[k_low, 2]) - ucfg.stance_z_target_m, ucfg.w_stance_z * c_eff)
                        # cross(R_f[:, 2], [0, 0, 1])[:2] == [R_f[1, 2], -R_f[0, 2]]
                        _push1(jr1[0], -float(R_f[1, 2]), ucfg.w_stance_flat * c_eff)
                        _push1(jr1[1], float(R_f[0, 2]), ucfg.w_stance_flat * c_eff)
                    if (1.0 - c_eff) > 0.05 and ucfg.w_swing_z > 0.0:
                        _push1(
                            j_c[2],
                            float(cw[k_low, 2]) - float(targets.foot_z_target[t, s]),
                            ucfg.w_swing_z * (1.0 - c_eff) * w_low,
                        )
                    foot_cw_xy.append(cw[:, :2])
                    foot_p_sc.append(p_sc[:2])
                    foot_J_sc.append(jp1[:2, :nv].copy())

                # 1d. Coupled CoM-over-support balance with early-expanding C1 smoothstep envelope
                # and dynamic DCM single-stance capture margin (no discontinuous support-switching jump).
                c0_e, c1_e = foot_c_eff[0], foot_c_eff[1]
                c_max = max(c0_e, c1_e)
                if c_max > 0.10:
                    mj.mj_jacSubtreeCom(model, data, j_com, b_root)
                    com_xy = data.subtree_com[b_root][:2]
                    j_com_v = j_com[:2, :nv]
                    w_tot = c0_e + c1_e
                    inv_w = 1.0 / w_tot
                    p_sup_mean = (c0_e * foot_p_sc[0] + c1_e * foot_p_sc[1]) * inv_w
                    J_sup_mean = (c0_e * foot_J_sc[0] + c1_e * foot_J_sc[1]) * inv_w
                    j_rel_com = j_com_v - J_sup_mean

                    c0p, c1p = c0_e ** 4, c1_e ** 4
                    a0 = c0p / max(c0p + c1p, 1e-12)
                    a1 = 1.0 - a0
                    beta = _smoothstep(
                        ucfg.support_hull_beta_lo, ucfg.support_hull_beta_hi, min(c0_e, c1_e)
                    )
                    single_deg = 1.0 - beta

                    vx_t = float(v_mac_frame[t, 0]) * w_low
                    vy_t = float(v_mac_frame[t, 1]) * w_low
                    v_spd = math.hypot(vx_t, vy_t)
                    dl_x, dl_y = 0.0, 0.0
                    if ucfg.dcm_cap_m > 0.0 and single_deg > 0.15 and v_spd > 1e-3:
                        s_d = single_deg / omega_lipm
                        dl_x, dl_y = vx_t * s_d, vy_t * s_d
                        dn = math.hypot(dl_x, dl_y)
                        if dn > ucfg.dcm_cap_m:
                            sc_d = ucfg.dcm_cap_m / dn
                            dl_x *= sc_d
                            dl_y *= sc_d

                    if ucfg.com_heading_frame_hull:
                        c0_loc = (foot_cw_xy[0] - p_sup_mean[None, :]) @ R2
                        c1_loc = (foot_cw_xy[1] - p_sup_mean[None, :]) @ R2
                        lo0_f0 = float(c0_loc[:, 0].min()) + ucfg.com_heel_margin_m
                        hi0_f0 = float(c0_loc[:, 0].max()) - ucfg.com_toe_margin_m
                        lo1_f0 = float(c0_loc[:, 1].min()) + ucfg.com_lat_margin_m
                        hi1_f0 = float(c0_loc[:, 1].max()) - ucfg.com_lat_margin_m
                        lo0_f1 = float(c1_loc[:, 0].min()) + ucfg.com_heel_margin_m
                        hi0_f1 = float(c1_loc[:, 0].max()) - ucfg.com_toe_margin_m
                        lo1_f1 = float(c1_loc[:, 1].min()) + ucfg.com_lat_margin_m
                        hi1_f1 = float(c1_loc[:, 1].max()) - ucfg.com_lat_margin_m
                        lo0 = (1.0 - beta) * (a0 * lo0_f0 + a1 * lo0_f1) + beta * min(lo0_f0, lo0_f1)
                        hi0 = (1.0 - beta) * (a0 * hi0_f0 + a1 * hi0_f1) + beta * max(hi0_f0, hi0_f1)
                        lo1 = (1.0 - beta) * (a0 * lo1_f0 + a1 * lo1_f1) + beta * min(lo1_f0, lo1_f1)
                        hi1 = (1.0 - beta) * (a0 * hi1_f0 + a1 * hi1_f1) + beta * max(hi1_f0, hi1_f1)
                        if lo0 > hi0:
                            lo0 = hi0 = 0.5 * (lo0 + hi0)
                        if lo1 > hi1:
                            lo1 = hi1 = 0.5 * (lo1 + hi1)
                        if ucfg.dcm_cap_m > 0.0 and single_deg > 0.15 and v_spd > 1e-3:
                            d0 = cpy * dl_x + spy * dl_y
                            d1 = -spy * dl_x + cpy * dl_y
                            cr, pr = float(ucfg.dcm_catch_ratio), float(ucfg.dcm_push_ratio)
                            lo0 += min(0.0, -cr * d0) + min(0.0, pr * d0)
                            hi0 += max(0.0, -cr * d0) + max(0.0, pr * d0)
                            lo1 += min(0.0, -cr * d1) + min(0.0, pr * d1)
                            hi1 += max(0.0, -cr * d1) + max(0.0, pr * d1)
                        dx_c = float(com_xy[0] - p_sup_mean[0])
                        dy_c = float(com_xy[1] - p_sup_mean[1])
                        cl0 = cpy * dx_c + spy * dy_c
                        cl1 = -spy * dx_c + cpy * dy_c
                        e0 = cl0 - min(max(cl0, lo0), hi0)
                        e1 = cl1 - min(max(cl1, lo1), hi1)
                        if math.hypot(e0, e1) > 1e-4:
                            _push_mat(
                                j_rel_com,
                                np.array([cpy * e0 - spy * e1, spy * e0 + cpy * e1], dtype=np.float64),
                                ucfg.w_com_hull * c_max,
                            )
                    else:
                        lo0_f0 = float(foot_cw_xy[0][:, 0].min()) + ucfg.com_margin_m
                        hi0_f0 = float(foot_cw_xy[0][:, 0].max()) - ucfg.com_margin_m
                        lo1_f0 = float(foot_cw_xy[0][:, 1].min()) + ucfg.com_margin_m
                        hi1_f0 = float(foot_cw_xy[0][:, 1].max()) - ucfg.com_margin_m
                        lo0_f1 = float(foot_cw_xy[1][:, 0].min()) + ucfg.com_margin_m
                        hi0_f1 = float(foot_cw_xy[1][:, 0].max()) - ucfg.com_margin_m
                        lo1_f1 = float(foot_cw_xy[1][:, 1].min()) + ucfg.com_margin_m
                        hi1_f1 = float(foot_cw_xy[1][:, 1].max()) - ucfg.com_margin_m
                        lo0 = (1.0 - beta) * (a0 * lo0_f0 + a1 * lo0_f1) + beta * min(lo0_f0, lo0_f1)
                        hi0 = (1.0 - beta) * (a0 * hi0_f0 + a1 * hi0_f1) + beta * max(hi0_f0, hi0_f1)
                        lo1 = (1.0 - beta) * (a0 * lo1_f0 + a1 * lo1_f1) + beta * min(lo1_f0, lo1_f1)
                        hi1 = (1.0 - beta) * (a0 * hi1_f0 + a1 * hi1_f1) + beta * max(hi1_f0, hi1_f1)
                        if lo0 > hi0:
                            lo0 = hi0 = 0.5 * (lo0 + hi0)
                        if lo1 > hi1:
                            lo1 = hi1 = 0.5 * (lo1 + hi1)
                        e0 = float(com_xy[0]) - min(max(float(com_xy[0]), lo0), hi0)
                        e1 = float(com_xy[1]) - min(max(float(com_xy[1]), lo1), hi1)
                        if math.hypot(e0, e1) > 1e-4:
                            _push_mat(j_rel_com, np.array([e0, e1], dtype=np.float64), ucfg.w_com_hull * c_max)

                    bx = float(ucfg.dcm_bias_coef) * dl_x
                    by = float(ucfg.dcm_bias_coef) * dl_y
                    bn = math.hypot(bx, by)
                    if ucfg.dcm_bias_cap_m > 0.0 and bn > ucfg.dcm_bias_cap_m:
                        sb = ucfg.dcm_bias_cap_m / bn
                        bx *= sb
                        by *= sb
                    dyn_soft = (
                        max(0.30, math.exp(-((v_spd / 0.40) ** 2)))
                        if (ucfg.dcm_cap_m > 0.0 and single_deg > 0.3)
                        else 1.0
                    )
                    _push_mat(
                        j_rel_com,
                        np.array(
                            [
                                float(com_xy[0] - p_sup_mean[0]) - ucfg.com_forward_bias_m * cpy - bx,
                                float(com_xy[1] - p_sup_mean[1]) - ucfg.com_forward_bias_m * spy - by,
                            ],
                            dtype=np.float64,
                        ),
                        ucfg.w_com_soft * dyn_soft * (1.0 + 3.0 * (1.0 - wb)) * c_max,
                    )

                # 1e-sc. Analytical geometry-native MuJoCo self-collision barrier (steeper inside d < 0)
                if self_coll_groups and it >= 2:
                    for j_sc_row, r_sc_val in compute_self_collision_residuals(
                        model,
                        data,
                        self_coll_groups,
                        ucfg.self_collision_margin_m,
                        nv,
                        jp1,
                        jp2,
                        fromto_buf,
                    ):
                        d_cur = r_sc_val + ucfg.self_collision_margin_m
                        w_sc = ucfg.w_self_coll * (
                            1.0 + 4.0 * max(0.0, -d_cur / max(ucfg.self_collision_margin_m, 1e-3))
                        )
                        _push1(j_sc_row, r_sc_val, w_sc)

                # Single BLAS dgemm per frame for all spatial residuals
                Jm = J_buf[:m_rows]
                Jw = Jm * w_buf[:m_rows, None]
                Ht = Jw.T @ Jm
                gt = Jw.T @ r_buf[:m_rows]

                # 1e. Joint limits, neutral standing prior & minimum knee flexion barrier (vectorized diagonal)
                q_cur = q_seq[t, 7 : 7 + n_dof]
                w_prior = ucfg.w_prior_base + ucfg.w_prior_low_conf * (1.0 - w_low)
                h_diag = Ht[diag_nv, diag_nv]
                h_diag[6:] += w_prior
                gt[6:] += w_prior * (q_cur - q_default)
                below = q_cur < pos_lo
                if np.any(below):
                    idx_b = np.flatnonzero(below)
                    h_diag[6 + idx_b] += ucfg.w_limit
                    gt[6 + idx_b] += ucfg.w_limit * (q_cur[idx_b] - pos_lo[idx_b])
                above = q_cur > pos_hi
                if np.any(above):
                    idx_a = np.flatnonzero(above)
                    h_diag[6 + idx_a] += ucfg.w_limit
                    gt[6 + idx_a] += ucfg.w_limit * (q_cur[idx_a] - pos_hi[idx_a])
                if ucfg.min_knee_flex_rad > 0.0:
                    for j_i in knee_idx_list:
                        if q_cur[j_i] < ucfg.min_knee_flex_rad:
                            h_diag[6 + j_i] += ucfg.w_knee_flex
                            gt[6 + j_i] += ucfg.w_knee_flex * (q_cur[j_i] - ucfg.min_knee_flex_rad)

                if t == 0:
                    h_diag[0] += 80.0
                    h_diag[1] += 80.0
                    gt[0] += 80.0 * q_seq[0, 0]
                    gt[1] += 80.0 * q_seq[0, 1]

                h_diag += lm_lam
                Ht[diag_nv, diag_nv] = h_diag
                c0 = t * nv
                ab[diag_r, c0 + ju] += Ht[iu, ju]
                rhs[c0 : c0 + nv] -= gt

            # 2. Coupled (t, t+1) temporal terms: stance zero-velocity, macro travel, velocity smoothness
            v_diff = np.zeros((max(0, T - 1), nv), dtype=np.float64)
            v_tmp_full = np.zeros(nv_full, dtype=np.float64)
            for t in range(T - 1):
                mj.mj_differentiatePos(model, v_tmp_full, 1.0, q_seq[t], q_seq[t + 1])
                v_diff[t] = v_tmp_full[:nv]

                c0 = t * nv
                c1 = (t + 1) * nv
                for s in (0, 1):
                    w_c = float(w_slip_edges[t, s])
                    if w_c > 0.05:
                        r_sl = sole_xy_all[t + 1, s] - sole_xy_all[t, s]
                        w_sl = ucfg.w_slip * w_c
                        if ucfg.slip_huber_delta_m > 0.0:
                            rn = float(np.linalg.norm(r_sl))
                            w_sl *= min(1.0, ucfg.slip_huber_delta_m / max(rn, 1e-6))
                        J0 = J_sole_xy_all[t, s]
                        J1 = J_sole_xy_all[t + 1, s]
                        wJ0 = w_sl * J0
                        wJ1 = w_sl * J1
                        B00 = wJ0.T @ J0
                        B11 = wJ1.T @ J1
                        B01 = -(wJ0.T @ J1)
                        ab[diag_r, c0 + ju] += B00[iu, ju]
                        ab[diag_r, c1 + ju] += B11[iu, ju]
                        ab[off1_r, c1 + off1_c] += B01
                        rhs[c0 : c0 + nv] += wJ0.T @ r_sl
                        rhs[c1 : c1 + nv] -= wJ1.T @ r_sl

            # Vectorized macro-travel + velocity smoothness across all (T - 1) edges
            if T > 1:
                rhs_2d = rhs.reshape(T, nv)
                ab_d0 = ab[kd].reshape(T, nv)
                ab_off1 = ab[kd - nv].reshape(T, nv)

                w_tr_vec = ucfg.w_travel * (0.15 + 0.85 * w_conf_edges)
                r_tr_all = (q_seq[1:, :2] - q_seq[:-1, :2]) - dt * targets.macro_vel_xy * w_conf_edges[:, None]
                ab_d0[:-1, :2] += w_tr_vec[:, None]
                ab_d0[1:, :2] += w_tr_vec[:, None]
                ab_off1[1:, :2] -= w_tr_vec[:, None]
                wtr_r = w_tr_vec[:, None] * r_tr_all
                rhs_2d[:-1, :2] += wtr_r
                rhs_2d[1:, :2] -= wtr_r

                ab_d0[:-1] += vel_w_diag[None, :]
                ab_d0[1:] += vel_w_diag[None, :]
                ab_off1[1:] -= vel_w_diag[None, :]
                wv_r_all = v_diff * vel_w_diag[None, :]
                rhs_2d[:-1] += wv_r_all
                rhs_2d[1:] -= wv_r_all

                # 3. Vectorized global C2 minimum-acceleration smoothness across all (T - 2) triplets
                if T > 2:
                    ab_off2 = ab[kd - 2 * nv].reshape(T, nv)
                    r_acc_all = v_diff[1:] - v_diff[:-1]
                    ab_d0[:-2] += acc_w_diag[None, :]
                    ab_d0[1:-1] += 4.0 * acc_w_diag[None, :]
                    ab_d0[2:] += acc_w_diag[None, :]
                    ab_off1[1:-1] -= 2.0 * acc_w_diag[None, :]
                    ab_off1[2:] -= 2.0 * acc_w_diag[None, :]
                    ab_off2[2:] += acc_w_diag[None, :]
                    wa_r_all = r_acc_all * acc_w_diag[None, :]
                    rhs_2d[:-2] -= wa_r_all
                    rhs_2d[1:-1] += 2.0 * wa_r_all
                    rhs_2d[2:] -= wa_r_all

            # 4. Exact symmetric banded Cholesky solve + Lie-group integration
            dx = solveh_banded(ab, rhs, lower=False, overwrite_ab=True, overwrite_b=True)
            dx_frames = dx.reshape(T, nv)
            norms = np.linalg.norm(dx_frames, axis=1, keepdims=True)
            scale = np.minimum(1.0, ucfg.max_step_norm_per_frame / np.maximum(norms, 1e-8))
            dx_frames *= scale
            final_step_rms = float(np.sqrt(np.mean(dx_frames ** 2)))

            dx_full = np.zeros(nv_full, dtype=np.float64)
            for t in range(T):
                dx_full[:nv] = dx_frames[t]
                dx_full[nv:] = 0.0
                mj.mj_integratePos(model, q_seq[t], dx_full, 1.0)
                q_seq[t, 7 : 7 + n_dof] = np.clip(q_seq[t, 7 : 7 + n_dof], pos_lo, pos_hi)
                if 7 + n_dof < nq_full:
                    q_seq[t, 7 + n_dof :] = 0.0

            lm_lam = max(0.25, lm_lam * 0.85)
            if final_step_rms < 1.5e-3 and it >= 5:
                break

        solve_s = time.perf_counter() - t_start
        meta = {
            "retarget_backend": "unified_kinodynamic",
            "solve_time_s": solve_s,
            "iters_run": iters_run,
            "final_step_rms": final_step_rms,
            **targets.stats,
            "source_motion_metadata": source_metadata,
        }
        return _resample_trajectory_lie(
            q_seq,
            src_fps=targets.fps,
            dst_fps=ucfg.output_fps,
            model=model,
            pos_lo=pos_lo,
            pos_hi=pos_hi,
            joint_names=list(spec.xml_order),
            robot_name=spec.name,
            geom=geom,
            floor_lift_m=ucfg.resample_floor_lift_m,
            metadata=meta,
        )
