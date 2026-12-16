"""Robot-agnostic unified spatio-temporal kinodynamic retargeter (U2).

Solves {root_pos(t), root_rot(t), dof_pos(t)} jointly across all frames via exact
symmetric block-pentadiagonal Cholesky Gauss-Newton (`scipy.linalg.solveh_banded`).
All robot morphology, geometry, joint limits, and weights are read exclusively from
`RobotSpec` (`config/robots/*/robot_*.yaml`) and `RetargetingConfig` (`retargeting_*.yaml`).
"""

from __future__ import annotations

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
)

from .canonical import CanonicalMotionTargets, extract_canonical_targets
from .config import RetargetingConfig, RobotSpec, UnifiedKinodynamicConfig


def _add_block_upper(ab: np.ndarray, kd: int, nv: int, bi: int, bj: int, block: np.ndarray) -> None:
    """Accumulate nv x nv block at block coordinates (bi, bj) with bi <= bj into LAPACK upper-banded `ab`."""
    c0 = bj * nv
    if bi == bj:
        iu, ju = np.triu_indices(nv)
        ab[kd + iu - ju, c0 + ju] += block[iu, ju]
    else:
        shift = (bi - bj) * nv
        rows = np.arange(nv)[:, None]
        cols = np.arange(nv)[None, :]
        ab[kd + shift + rows - cols, c0 + cols] += block


def _soft_upright_target(torso_up: np.ndarray, w_biped: float, max_tilt_deg: float = 14.0) -> np.ndarray:
    """Smoothly blend human torso_up toward world +Z with tanh tilt ceiling."""
    z_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tilt = float(np.arccos(np.clip(torso_up[2], -1.0, 1.0)))
    max_rad = float(np.deg2rad(max_tilt_deg))
    eff_tilt = w_biped * max_rad * float(np.tanh(tilt / max(max_rad, 1e-6)))
    if eff_tilt < 1e-4 or tilt < 1e-5:
        return z_w
    horiz = torso_up[:2]
    hn = float(np.linalg.norm(horiz))
    if hn < 1e-6:
        return z_w
    h_u = horiz / hn
    return np.array([h_u[0] * np.sin(eff_tilt), h_u[1] * np.sin(eff_tilt), np.cos(eff_tilt)], dtype=np.float64)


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
        kd = 3 * nv - 1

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
        acc_w_diag[:3] = ucfg.w_acc_root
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
        z_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        lm_lam = float(ucfg.lm_damping)
        final_step_rms = 0.0
        n_corners = sole_corners_local.shape[0]
        iters_run = 0

        for it in range(ucfg.n_iters):
            iters_run = it + 1
            ab = np.zeros((kd + 1, T * nv), dtype=np.float64)
            rhs = np.zeros(T * nv, dtype=np.float64)

            for t in range(T):
                data.qpos[:] = q_seq[t]
                mj.mj_fwdPosition(model, data)
                mj.mj_comPos(model, data)

                Ht = np.zeros((nv, nv), dtype=np.float64)
                gt = np.zeros(nv, dtype=np.float64)

                def _add_res(J: np.ndarray, r: np.ndarray, w: float) -> None:
                    if w <= 1e-9:
                        return
                    nonlocal Ht, gt
                    if J.ndim == 1:
                        Jv = J[:nv]
                        Ht += w * np.outer(Jv, Jv)
                        gt += w * float(r) * Jv
                    else:
                        Jv = J[:, :nv]
                        Ht += w * (Jv.T @ Jv)
                        gt += w * (Jv.T @ r)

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
                    _add_res(jp2 - jp1, (p_el - p_sh) - geom.upper_arm_length_m * u_ua, w_arm)

                    mj.mj_jac(model, data, jp1, None, p_wr, b_el)
                    _add_res(jp1 - jp2, (p_wr - p_el) - geom.forearm_length_m * u_fa, w_arm * 1.15)

                # 1b. Pelvis yaw, torso yaw, torso uprightness & reachable pelvis height
                py = float(targets.pelvis_yaw[t])
                ty = float(targets.torso_yaw[t])
                pf_des = np.array([np.cos(py), np.sin(py), 0.0])
                tf_des = np.array([np.cos(ty), np.sin(ty), 0.0])

                pf_cur = np.array([R_pel[0, 0], R_pel[1, 0], 0.0])
                pf_n = max(float(np.linalg.norm(pf_cur)), 1e-6)
                _add_res(j_pel_r[2, :], -float(np.cross(pf_cur / pf_n, pf_des)[2]), ucfg.w_pelvis_yaw * (0.3 + 0.7 * wv))

                tf_cur = np.array([R_tor[0, 0], R_tor[1, 0], 0.0])
                tf_n = max(float(np.linalg.norm(tf_cur)), 1e-6)
                _add_res(j_tor_r[2, :], -float(np.cross(tf_cur / tf_n, tf_des)[2]), ucfg.w_torso_yaw * (0.3 + 0.7 * wv))

                up_des = _soft_upright_target(targets.torso_up[t], wb, max_tilt_deg=14.0)
                _add_res(j_tor_r[:2, :], -np.cross(R_tor[:, 2], up_des)[:2], ucfg.w_torso_up)

                pz_des = wb * float(targets.pelvis_z_target[t]) + (1.0 - wb) * geom.nominal_pelvis_height_m
                _add_res(j_pel_p[2, :], float(p_base[2] - pz_des), ucfg.w_pelvis_z)

                # 1c. Feet: pelvis-relative posture, exact sole non-penetration, stance Z & flatness
                R_yaw_only = np.array(
                    [[np.cos(py), -np.sin(py), 0.0], [np.sin(py), np.cos(py), 0.0], [0.0, 0.0, 1.0]]
                )
                stance_corners_xy = []
                sup_j_list = []
                sup_p_list = []
                sup_w_list = []

                for s, (bid, ank_rel_h, neu_rel) in enumerate((
                    (b_lfoot, targets.l_ankle_rel[t], neu_ank_l),
                    (b_rfoot, targets.r_ankle_rel[t], neu_ank_r),
                )):
                    c_s = float(targets.contact_prob[t, s])
                    c_eff = max(c_s, (1.0 - wb) * 0.9)

                    p_f = data.xpos[bid]
                    R_f = data.xmat[bid].reshape(3, 3)
                    p_sc = p_f + R_f @ sole_center_local
                    mj.mj_jac(model, data, jp1, jr1, p_sc, bid)
                    sole_xy_all[t, s] = p_sc[:2]
                    J_sole_xy_all[t, s] = jp1[:2, :nv]

                    if ucfg.use_sole_center_target:
                        neu_world = R_yaw_only @ (neu_rel + sole_center_local)
                        rel_des = w_low * ank_rel_h + (1.0 - w_low) * neu_world
                        _add_res(jp1 - j_pel_p, (p_sc - p_base) - rel_des, ucfg.w_lower_rel * (0.4 + 0.6 * w_low))
                    else:
                        neu_world = R_yaw_only @ neu_rel
                        rel_des = w_low * ank_rel_h + (1.0 - w_low) * neu_world
                        mj.mj_jacBody(model, data, jp2, None, bid)
                        _add_res(jp2 - j_pel_p, (p_f - p_base) - rel_des, ucfg.w_lower_rel * (0.4 + 0.6 * w_low))

                    ff_des = np.array([targets.foot_fwd_xy[t, s, 0], targets.foot_fwd_xy[t, s, 1], 0.0])
                    ff_des = w_low * ff_des + (1.0 - w_low) * pf_des
                    ff_des /= max(float(np.linalg.norm(ff_des)), 1e-6)
                    ff_cur = np.array([R_f[0, 0], R_f[1, 0], 0.0])
                    ff_cur /= max(float(np.linalg.norm(ff_cur)), 1e-6)
                    _add_res(jr1[2, :], -float(np.cross(ff_cur, ff_des)[2]), ucfg.w_foot_yaw)

                    cw = p_f[None, :] + (sole_corners_local @ R_f.T)
                    k_low = int(np.argmin(cw[:, 2]))
                    for k in range(n_corners):
                        cz = float(cw[k, 2])
                        if cz < 0.0005:
                            mj.mj_jac(model, data, j_c, None, cw[k], bid)
                            _add_res(j_c[2, :], cz - 0.0005, ucfg.w_pen)
                    mj.mj_jac(model, data, j_c, None, cw[k_low], bid)
                    if c_eff > 0.05:
                        _add_res(j_c[2, :], float(cw[k_low, 2]) - ucfg.stance_z_target_m, ucfg.w_stance_z * c_eff)
                        _add_res(jr1[:2, :], -np.cross(R_f[:, 2], z_world)[:2], ucfg.w_stance_flat * c_eff)
                    if (1.0 - c_eff) > 0.05 and ucfg.w_swing_z > 0.0:
                        z_sw_tgt = float(targets.foot_z_target[t, s])
                        _add_res(
                            j_c[2, :],
                            float(cw[k_low, 2]) - z_sw_tgt,
                            ucfg.w_swing_z * (1.0 - c_eff) * w_low,
                        )
                    if c_eff > 0.25:
                        stance_corners_xy.append(cw[:, :2])
                        sup_p_list.append(p_sc[:2])
                        sup_j_list.append(jp1[:2, :nv].copy())
                        sup_w_list.append(c_eff)

                # 1d. Coupled CoM-over-support balance with dynamic DCM single-stance capture envelope
                if sup_w_list:
                    mj.mj_jacSubtreeCom(model, data, j_com, b_root)
                    com_xy = data.subtree_com[b_root][:2]
                    j_com_v = j_com[:2, :nv]
                    w_sum = sum(sup_w_list)
                    p_sup_mean = sum(w * p for w, p in zip(sup_w_list, sup_p_list)) / w_sum
                    J_sup_mean = sum(w * J for w, J in zip(sup_w_list, sup_j_list)) / w_sum

                    v_t = v_mac_frame[t] * w_low
                    v_spd = float(np.linalg.norm(v_t))
                    single_deg = 1.0 - min(float(targets.contact_prob[t, 0]), float(targets.contact_prob[t, 1]))
                    d_lipm_w = np.zeros(2, dtype=np.float64)
                    if ucfg.dcm_cap_m > 0.0 and single_deg > 0.2 and v_spd > 1e-3:
                        d_raw = (v_t / omega_lipm) * single_deg
                        dn = float(np.linalg.norm(d_raw))
                        if dn > ucfg.dcm_cap_m:
                            d_raw = d_raw * (ucfg.dcm_cap_m / dn)
                        d_lipm_w = d_raw

                    all_c = np.vstack(stance_corners_xy)
                    if ucfg.com_heading_frame_hull:
                        R2 = R_yaw_only[:2, :2]
                        c_loc = (all_c - p_sup_mean[None, :]) @ R2
                        com_loc = R2.T @ (com_xy - p_sup_mean)
                        lo_loc = np.array([
                            float(c_loc[:, 0].min()) + ucfg.com_heel_margin_m,
                            float(c_loc[:, 1].min()) + ucfg.com_lat_margin_m,
                        ])
                        hi_loc = np.array([
                            float(c_loc[:, 0].max()) - ucfg.com_toe_margin_m,
                            float(c_loc[:, 1].max()) - ucfg.com_lat_margin_m,
                        ])
                        for d_i in range(2):
                            if lo_loc[d_i] > hi_loc[d_i]:
                                mid = 0.5 * (lo_loc[d_i] + hi_loc[d_i])
                                lo_loc[d_i] = hi_loc[d_i] = mid
                        if ucfg.dcm_cap_m > 0.0 and single_deg > 0.2 and v_spd > 1e-3:
                            d_loc = R2.T @ d_lipm_w
                            d_catch = -float(ucfg.dcm_catch_ratio) * d_loc
                            d_push = float(ucfg.dcm_push_ratio) * d_loc
                            lo_loc = lo_loc + np.minimum(0.0, d_catch) + np.minimum(0.0, d_push)
                            hi_loc = hi_loc + np.maximum(0.0, d_catch) + np.maximum(0.0, d_push)
                        err_loc = com_loc - np.clip(com_loc, lo_loc, hi_loc)
                        if float(np.linalg.norm(err_loc)) > 1e-4:
                            _add_res(j_com_v - J_sup_mean, R2 @ err_loc, ucfg.w_com_hull)
                    else:
                        lo_box = all_c.min(axis=0) + ucfg.com_margin_m
                        hi_box = all_c.max(axis=0) - ucfg.com_margin_m
                        for d_i in range(2):
                            if lo_box[d_i] > hi_box[d_i]:
                                mid = 0.5 * (all_c[:, d_i].min() + all_c[:, d_i].max())
                                lo_box[d_i] = hi_box[d_i] = mid
                        err_hull = com_xy - np.clip(com_xy, lo_box, hi_box)
                        if float(np.linalg.norm(err_hull)) > 1e-4:
                            _add_res(j_com_v - J_sup_mean, err_hull, ucfg.w_com_hull)

                    b_vec = float(ucfg.dcm_bias_coef) * d_lipm_w
                    bn = float(np.linalg.norm(b_vec))
                    if ucfg.dcm_bias_cap_m > 0.0 and bn > ucfg.dcm_bias_cap_m:
                        b_vec = b_vec * (ucfg.dcm_bias_cap_m / bn)
                    p_com_tgt = p_sup_mean + ucfg.com_forward_bias_m * R_yaw_only[:2, 0] + b_vec
                    dyn_soft = (
                        max(0.30, float(np.exp(-((v_spd / 0.40) ** 2))))
                        if (ucfg.dcm_cap_m > 0.0 and single_deg > 0.3)
                        else 1.0
                    )
                    _add_res(
                        j_com_v - J_sup_mean,
                        com_xy - p_com_tgt,
                        ucfg.w_com_soft * dyn_soft * (1.0 + 3.0 * (1.0 - wb)),
                    )

                # 1e. Joint limits, neutral standing prior & minimum knee flexion barrier
                q_cur = q_seq[t, 7 : 7 + n_dof]
                w_prior = ucfg.w_prior_base + ucfg.w_prior_low_conf * (1.0 - w_low)
                for j_i in range(n_dof):
                    col = 6 + j_i
                    Ht[col, col] += w_prior
                    gt[col] += w_prior * (q_cur[j_i] - q_default[j_i])
                    if q_cur[j_i] < pos_lo[j_i]:
                        Ht[col, col] += ucfg.w_limit
                        gt[col] += ucfg.w_limit * (q_cur[j_i] - pos_lo[j_i])
                    elif q_cur[j_i] > pos_hi[j_i]:
                        Ht[col, col] += ucfg.w_limit
                        gt[col] += ucfg.w_limit * (q_cur[j_i] - pos_hi[j_i])
                    if ucfg.min_knee_flex_rad > 0.0 and j_i in knee_indices and q_cur[j_i] < ucfg.min_knee_flex_rad:
                        Ht[col, col] += ucfg.w_knee_flex
                        gt[col] += ucfg.w_knee_flex * (q_cur[j_i] - ucfg.min_knee_flex_rad)

                if t == 0:
                    Ht[0, 0] += 80.0
                    Ht[1, 1] += 80.0
                    gt[0] += 80.0 * q_seq[0, 0]
                    gt[1] += 80.0 * q_seq[0, 1]

                Ht[np.diag_indices(nv)] += lm_lam
                _add_block_upper(ab, kd, nv, t, t, Ht)
                rhs[t * nv : (t + 1) * nv] -= gt

            # 2. Coupled (t, t+1) temporal terms: stance zero-velocity, macro travel, velocity smoothness
            v_diff = np.zeros((max(0, T - 1), nv), dtype=np.float64)
            v_tmp_full = np.zeros(nv_full, dtype=np.float64)
            for t in range(T - 1):
                mj.mj_differentiatePos(model, v_tmp_full, 1.0, q_seq[t], q_seq[t + 1])
                v_diff[t] = v_tmp_full[:nv]

                for s in (0, 1):
                    w_c = float(targets.contact_prob[t, s] * targets.contact_prob[t + 1, s])
                    w_c = max(w_c, (1.0 - float(targets.w_biped[t])) * (1.0 - float(targets.w_biped[t + 1])) * 0.85)
                    if w_c > 0.05:
                        w_sl = ucfg.w_slip * w_c
                        r_sl = sole_xy_all[t + 1, s] - sole_xy_all[t, s]
                        J0 = J_sole_xy_all[t, s]
                        J1 = J_sole_xy_all[t + 1, s]
                        _add_block_upper(ab, kd, nv, t, t, w_sl * (J0.T @ J0))
                        _add_block_upper(ab, kd, nv, t + 1, t + 1, w_sl * (J1.T @ J1))
                        _add_block_upper(ab, kd, nv, t, t + 1, -w_sl * (J0.T @ J1))
                        rhs[t * nv : (t + 1) * nv] += w_sl * (J0.T @ r_sl)
                        rhs[(t + 1) * nv : (t + 2) * nv] -= w_sl * (J1.T @ r_sl)

                w_conf_t = 0.5 * (
                    float(targets.w_vis[t] * targets.w_biped[t])
                    + float(targets.w_vis[t + 1] * targets.w_biped[t + 1])
                )
                r_tr = (q_seq[t + 1, :2] - q_seq[t, :2]) - dt * targets.macro_vel_xy[t] * w_conf_t
                w_tr = ucfg.w_travel * (0.15 + 0.85 * w_conf_t)
                for d_i in range(2):
                    i0 = t * nv + d_i
                    i1 = (t + 1) * nv + d_i
                    ab[kd, i0] += w_tr
                    ab[kd, i1] += w_tr
                    ab[kd - nv, i1] -= w_tr
                    rhs[i0] += w_tr * r_tr[d_i]
                    rhs[i1] -= w_tr * r_tr[d_i]

                i0_s = slice(t * nv, (t + 1) * nv)
                i1_s = slice((t + 1) * nv, (t + 2) * nv)
                ab[kd, i0_s] += vel_w_diag
                ab[kd, i1_s] += vel_w_diag
                ab[kd - nv, i1_s] -= vel_w_diag
                wv_r = vel_w_diag * v_diff[t]
                rhs[i0_s] += wv_r
                rhs[i1_s] -= wv_r

            # 3. Coupled (t-1, t, t+1) global C2 minimum-acceleration smoothness
            for t in range(1, T - 1):
                r_acc = v_diff[t] - v_diff[t - 1]
                s0 = slice((t - 1) * nv, t * nv)
                s1 = slice(t * nv, (t + 1) * nv)
                s2 = slice((t + 1) * nv, (t + 2) * nv)
                ab[kd, s0] += acc_w_diag
                ab[kd, s1] += 4.0 * acc_w_diag
                ab[kd, s2] += acc_w_diag
                ab[kd - nv, s1] -= 2.0 * acc_w_diag
                ab[kd - nv, s2] -= 2.0 * acc_w_diag
                ab[kd - 2 * nv, s2] += acc_w_diag
                wa_r = acc_w_diag * r_acc
                rhs[s0] -= wa_r
                rhs[s1] += 2.0 * wa_r
                rhs[s2] -= wa_r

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
