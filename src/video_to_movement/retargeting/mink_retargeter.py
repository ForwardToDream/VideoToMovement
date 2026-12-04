"""Mink differential IK human-to-robot retargeter for Roban S17."""

from __future__ import annotations

from typing import Dict, List, Tuple

import mink
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from video_to_movement.common import (
    HumanMotionData,
    RobotTrajectoryData,
    estimate_smpl24_flight_clearance,
)

from .config import RetargetingConfig, RobotSpec

# SMPL-24 joint indices (matches video_to_movement.vision.skeleton.SMPL_24_JOINT_NAMES)
_PELVIS = 0
_L_HIP, _R_HIP = 1, 2
_SPINE1 = 3
_L_KNEE, _R_KNEE = 4, 5
_SPINE2 = 6
_L_ANKLE, _R_ANKLE = 7, 8
_SPINE3 = 9
_L_FOOT, _R_FOOT = 10, 11
_NECK = 12
_HEAD = 15
_L_SH, _R_SH = 16, 17
_L_ELB, _R_ELB = 18, 19
_L_WRI, _R_WRI = 20, 21
_ARM_SIDES = (
    ("l", _L_SH, _L_ELB, _L_WRI),
    ("r", _R_SH, _R_ELB, _R_WRI),
)


def _norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else fallback.copy()


def _frame_from_zx(z_vec: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    z = _norm(z_vec, np.array([0.0, 0.0, 1.0]))
    y = _norm(np.cross(z, x_hint), np.array([0.0, 1.0, 0.0]))
    x = _norm(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    return np.column_stack([x, y, z])


def _frame_from_zy(z_vec: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    z = _norm(z_vec, np.array([0.0, 0.0, 1.0]))
    x = _norm(np.cross(y_hint, z), np.array([1.0, 0.0, 0.0]))
    y = _norm(np.cross(z, x), np.array([0.0, 1.0, 0.0]))
    return np.column_stack([x, y, z])


class MinkHumanRetargeter:
    """Whole-body differential IK retargeter using MuJoCo + Mink QP solver."""

    def __init__(
        self,
        robot_spec: RobotSpec,
        cfg: RetargetingConfig,
        *,
        defer_arm_velocity_limits: bool = False,
    ) -> None:
        self.robot_spec = robot_spec
        self.cfg = cfg
        self.defer_arm_velocity_limits = cfg.use_velocity_limit and defer_arm_velocity_limits
        self.model = mj.MjModel.from_xml_path(str(robot_spec.mjcf_xml))
        self.configuration = mink.Configuration(self.model)

        # Verify joint names align with RobotSpec xml_order
        self.joint_names = [
            mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            for i in range(6, self.model.nv)
        ]

        # Extract neutral robot reference heights & link positions
        self._init_neutral_pose(apply_knee_flex=False)
        if self.cfg.min_knee_angle_rad > 0.0:
            for kname in self.cfg.knee_joints:
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, kname)
                if jid >= 0:
                    lo, hi = self.model.jnt_range[jid]
                    self.model.jnt_range[jid, 0] = max(
                        float(lo), min(float(self.cfg.min_knee_angle_rad), float(hi) - 1e-3)
                    )
        self.robot_ref_pos = self._read_body_positions(
            (
                "base_link",
                "waist_yaw_link",
                "site_left_shoulder",
                "site_right_shoulder",
                "leg_l3_link",
                "leg_l4_link",
                "leg_l6_link",
                "toe_l6_front",
                "leg_r3_link",
                "leg_r4_link",
                "leg_r6_link",
                "toe_r6_front",
                "zarm_l3_link",
                "zarm_l4_link",
                "zarm_r3_link",
                "zarm_r4_link",
            )
        )
        self.robot_hip_to_ankle_h = float(
            self.robot_ref_pos["leg_l3_link"][2] - self.robot_ref_pos["leg_l6_link"][2]
        )
        self.robot_torso_h = float(
            self.robot_ref_pos["site_left_shoulder"][2] - self.robot_ref_pos["waist_yaw_link"][2]
        )
        self.robot_shoulder_half_w = float(
            abs(self.robot_ref_pos["site_left_shoulder"][1])
        )
        self.robot_ankle_z = float(self.robot_ref_pos["leg_l6_link"][2])
        self.robot_toe_z = float(self.robot_ref_pos["toe_l6_front"][2])
        self.robot_foot_len = float(
            self.robot_ref_pos["toe_l6_front"][0] - self.robot_ref_pos["leg_l6_link"][0]
        )
        self._floor_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "floor")
        self._robot_collision_geoms = [
            g
            for g in range(self.model.ngeom)
            if g != self._floor_id
            and (self.model.geom_contype[g] > 0 or self.model.geom_conaffinity[g] > 0)
        ]
        l_foot_bids = {
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, b)
            for b in ("leg_l6_link", "toe_l6_front")
        }
        l_foot_geoms = [
            g for g in self._robot_collision_geoms if int(self.model.geom_bodyid[g]) in l_foot_bids
        ]
        if self._floor_id >= 0 and l_foot_geoms:
            neutral_sole_dist = min(
                float(mj.mj_geomDistance(self.model, self.configuration.data, self._floor_id, g, 2.0, None))
                for g in l_foot_geoms
            )
            self.robot_ankle_above_sole = self.robot_ankle_z - neutral_sole_dist
        else:
            self.robot_ankle_above_sole = self.robot_ankle_z

        self._init_neutral_pose(apply_knee_flex=True)
        self._setup_arm_landmarks()
        self._setup_tasks()

    def _init_neutral_pose(self, apply_knee_flex: bool = True) -> None:
        self.configuration.data.qpos[:] = 0.0
        self.configuration.data.qpos[2] = 0.77
        self.configuration.data.qpos[3] = 1.0  # wxyz identity
        for jnt in range(self.model.njnt):
            if self.model.jnt_type[jnt] == mj.mjtJoint.mjJNT_FREE:
                continue
            if self.model.jnt_limited[jnt]:
                padr = self.model.jnt_qposadr[jnt]
                lo, hi = self.model.jnt_range[jnt]
                self.configuration.data.qpos[padr] = float(np.clip(0.0, lo, hi))
        if apply_knee_flex and self.cfg.initial_knee_flexion_fraction > 0.0:
            frac = float(np.clip(self.cfg.initial_knee_flexion_fraction, 0.0, 1.0))
            for kname in ("leg_l4_joint", "leg_r4_joint"):
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, kname)
                if jid >= 0:
                    lo, hi = self.model.jnt_range[jid]
                    self.configuration.data.qpos[self.model.jnt_qposadr[jid]] = lo + frac * (hi - lo)
        self.configuration.update()

    def _read_body_positions(self, names: Tuple[str, ...]) -> Dict[str, np.ndarray]:
        return {
            n: self.configuration.data.xpos[
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, n)
            ].copy()
            for n in names
        }

    def _setup_arm_landmarks(self) -> None:
        landmarks = self.robot_spec.pose_landmarks
        if landmarks is None:
            self._wrist_offset = None
            return
        data = self.configuration.data
        torso = self.model.body(landmarks.torso).id
        ids = [self.model.body(name).id for name in (*landmarks.shoulders, landmarks.head)]
        self._arm_anchors = (data.xpos[ids] - data.xpos[torso]) @ data.xmat[torso].reshape(3, 3)
        self._wrist_offset = np.asarray(landmarks.wrist_offset_local_m)
        elbows = [self.model.body(name).id for name in landmarks.forearms]
        self._arm_lengths = np.linalg.norm(data.xpos[elbows] - data.xpos[ids[:2]], axis=1)
        self._arm_lengths += np.linalg.norm(self._wrist_offset)

    def _setup_tasks(self) -> None:
        wrist_cost = 35.0 if self._wrist_offset is not None else 0.0
        spec = [
            ("waist_yaw_link", 40.0, 15.0),
            ("base_link", 0.0, 20.0),
            ("site_left_shoulder", 12.0, 0.0),
            ("site_right_shoulder", 12.0, 0.0),
            ("leg_l3_link", 8.0, 6.0),
            ("leg_l4_link", 10.0, 6.0),
            ("leg_l6_link", 50.0, 10.0),
            ("toe_l6_front", 45.0, 0.0),
            ("leg_r3_link", 8.0, 6.0),
            ("leg_r4_link", 10.0, 6.0),
            ("leg_r6_link", 50.0, 10.0),
            ("toe_r6_front", 45.0, 0.0),
            ("zarm_l3_link", 0.0, 14.0),
            ("zarm_l4_link", wrist_cost, 14.0),
            ("zarm_r3_link", 0.0, 14.0),
            ("zarm_r4_link", wrist_cost, 14.0),
        ]
        self.frame_tasks: Dict[str, mink.FrameTask | mink.RelativeFrameTask] = {}
        self.tasks: List[mink.Task] = []
        for frame_name, pos_cost, ori_cost in spec:
            costs = dict(position_cost=pos_cost, orientation_cost=ori_cost, lm_damping=1.0)
            if frame_name.startswith("zarm_"):
                # Keep arm articulation independent of torso alignment.
                t = mink.RelativeFrameTask(frame_name, "body", "base_link", "body", **costs)
            else:
                t = mink.FrameTask(frame_name, "body", **costs)
            self.frame_tasks[frame_name] = t
            self.tasks.append(t)

        if self.cfg.posture_weight > 0.0:
            pt = mink.PostureTask(self.model, cost=self.cfg.posture_weight)
            pt.set_target_from_configuration(self.configuration)
            self.tasks.append(pt)

        # Temporal damping task anchored to previous frame's solved configuration
        self.prev_pose_task = mink.PostureTask(self.model, cost=0.20)
        self.prev_pose_task.set_target_from_configuration(self.configuration)
        self.tasks.append(self.prev_pose_task)
        self._prev_arm_y: Dict[str, np.ndarray] = {}
        self._prev_foot_dir: Dict[str, np.ndarray] = {}
        self._neutral_foot_pitch = np.zeros(2)

        self.limits: List[mink.Limit] = [mink.ConfigurationLimit(self.model)]
        if self.cfg.use_velocity_limit:
            vlim = {
                j.name: min(j.vel_limit_rad_s, self.cfg.max_joint_vel_rad_s)
                for j in self.robot_spec.joints
                if not self.defer_arm_velocity_limits or j.group not in {"left_arm", "right_arm"}
            }
            self.limits.append(mink.VelocityLimit(self.model, vlim))
        self._base_limits: List[mink.Limit] = list(self.limits)
        if self.cfg.use_collision_avoidance and self.cfg.collision_body_pairs:
            geom_pairs = self._resolve_collision_geom_pairs(self.cfg.collision_body_pairs)
            if geom_pairs:
                self.limits.append(
                    mink.limits.CollisionAvoidanceLimit(
                        model=self.model,
                        geom_pairs=geom_pairs,
                        gain=self.cfg.collision_gain,
                        minimum_distance_from_collisions=self.cfg.collision_min_distance_m,
                        collision_detection_distance=self.cfg.collision_detection_distance_m,
                    )
                )

    def _resolve_collision_geom_pairs(
        self, body_pairs: List[Tuple[List[str], List[str]]]
    ) -> List[Tuple[List[int], List[int]]]:
        """Resolve body-name pairs to active MuJoCo collision geom ID pairs."""
        body_geoms: Dict[str, List[int]] = {}
        for g in range(self.model.ngeom):
            if self.model.geom_contype[g] == 0 and self.model.geom_conaffinity[g] == 0:
                continue
            bname = mj.mj_id2name(
                self.model, mj.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])
            )
            if bname and bname != "world":
                body_geoms.setdefault(bname, []).append(g)

        resolved: List[Tuple[List[int], List[int]]] = []
        for group_a, group_b in body_pairs:
            geoms_a = [g for b in group_a for g in body_geoms.get(b, ())]
            geoms_b = [g for b in group_b for g in body_geoms.get(b, ())]
            if geoms_a and geoms_b:
                resolved.append((geoms_a, geoms_b))
        return resolved

    def _compute_morph_scales(self, k3: np.ndarray) -> Tuple[float, float]:
        human_hip_to_ank = float(
            np.median(
                0.5 * (k3[:, _L_HIP, 2] + k3[:, _R_HIP, 2])
                - 0.5 * (k3[:, _L_ANKLE, 2] + k3[:, _R_ANKLE, 2])
            )
        )
        human_torso_h = float(
            np.median(
                0.5 * (k3[:, _L_SH, 2] + k3[:, _R_SH, 2]) - k3[:, _PELVIS, 2]
            )
        )
        leg_scale = float(np.clip(self.robot_hip_to_ankle_h / max(human_hip_to_ank, 0.3), 0.35, 1.2))
        torso_scale = float(np.clip(self.robot_torso_h / max(human_torso_h, 0.2), 0.4, 1.3))
        return leg_scale, torso_scale

    def _seed_arms(self, targets: Dict[str, mink.SE3]) -> None:
        """Find each first-frame arm direction from several bounded initial poses."""
        model = self.model
        data = mj.MjData(model)
        data.qpos[:] = self.configuration.data.qpos
        base = model.body("base_link").id
        for side, *_ in _ARM_SIDES:
            ids = [model.joint(f"zarm_{side}{number}_joint").id for number in range(1, 5)]
            indices = model.jnt_qposadr[ids]
            lower, upper = model.jnt_range[ids].T
            arms = [f"zarm_{side}{number}_link" for number in (3, 4)]
            bodies = [model.body(name).id for name in arms]
            target = np.stack([targets[name].rotation().as_matrix()[:, 2] for name in arms])
            start = data.qpos[indices].copy()
            bend = -np.arccos(np.clip(target[0] @ target[1], -1.0, 1.0))

            def residual(q: np.ndarray) -> np.ndarray:
                data.qpos[indices] = q
                mj.mj_kinematics(model, data)
                torso = data.xmat[base].reshape(3, 3)
                z = data.xmat[bodies].reshape(-1, 3, 3)[:, :, 2]
                return (z @ torso - target).ravel()

            best = start
            best_error = np.linalg.norm(residual(start))
            # Explore shoulder pitch and axial rotation branches on both sides.
            seeds = ((0, 0), (-1.6, 0), (1.6, 0), (0, -1.2), (0, 1.2), (-2.4, 1.2), (-2.4, -1.2))
            for pitch, yaw in seeds:
                initial = np.clip([pitch, 0.0, yaw, bend], lower, upper)
                fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=45)
                score = np.linalg.norm(fit.fun) + 0.01 * np.linalg.norm(fit.x - start)
                if score >= best_error:
                    continue
                data.qpos[indices] = fit.x
                mj.mj_forward(model, data)
                if any(c.dist < -0.002 and self._floor_id not in (c.geom1, c.geom2) for c in data.contact):
                    continue
                best, best_error = fit.x, score
            data.qpos[indices] = best
        self.configuration.update(data.qpos)

    @staticmethod
    def _foot_pitch(points: np.ndarray) -> np.ndarray:
        vec = points[..., [_L_FOOT, _R_FOOT], :] - points[..., [_L_ANKLE, _R_ANKLE], :]
        return np.arctan2(vec[..., 2], np.linalg.norm(vec[..., :2], axis=-1))

    def _build_frame_targets(
        self,
        pts: np.ndarray,
        leg_scale: float,
        torso_scale: float,
        ground_z: float,
        target_clearance_m: float = 0.0,
    ) -> Dict[str, mink.SE3]:
        pelvis = pts[_PELVIS]
        hip_left = pts[_L_HIP] - pts[_R_HIP]
        sh_left = pts[_L_SH] - pts[_R_SH]
        torso_up = 0.5 * (pts[_L_SH] + pts[_R_SH]) - pelvis

        r_pelvis = _frame_from_zy(torso_up, hip_left)
        r_torso = _frame_from_zy(pts[_NECK] - pts[_SPINE1], sh_left)
        pelvis_fwd = r_pelvis[:, 0]

        # Scale root & legs uniformly by leg_scale, upper body relative to pelvis by torso_scale
        def _scale_pt(idx: int, s: float, z_shift: float = 0.0) -> np.ndarray:
            p = pelvis * leg_scale + (pts[idx] - pelvis) * s
            p[2] += z_shift
            return p

        # Align lowest foot target to robot sole ground height + verified airborne clearance
        l_ank_raw = _scale_pt(_L_ANKLE, leg_scale)
        r_ank_raw = _scale_pt(_R_ANKLE, leg_scale)
        z_shift = (
            ground_z + self.robot_ankle_above_sole + float(target_clearance_m)
        ) - min(float(l_ank_raw[2]), float(r_ank_raw[2]))

        p_pelvis = pelvis * leg_scale
        p_pelvis[2] += z_shift
        p_l_hip = _scale_pt(_L_HIP, leg_scale, z_shift)
        p_r_hip = _scale_pt(_R_HIP, leg_scale, z_shift)
        p_l_knee = _scale_pt(_L_KNEE, leg_scale, z_shift)
        p_r_knee = _scale_pt(_R_KNEE, leg_scale, z_shift)
        p_l_ank = l_ank_raw.copy()
        p_l_ank[2] += z_shift
        p_r_ank = r_ank_raw.copy()
        p_r_ank[2] += z_shift

        # Preserve ankle-to-toe pitch changes around the clip's neutral angle.
        prev_lf = self._prev_foot_dir.get("l", pelvis_fwd)
        prev_rf = self._prev_foot_dir.get("r", pelvis_fwd)
        l_foot_dir = _norm(np.array([pts[_L_FOOT, 0] - pts[_L_ANKLE, 0], pts[_L_FOOT, 1] - pts[_L_ANKLE, 1], 0.0]), prev_lf)
        r_foot_dir = _norm(np.array([pts[_R_FOOT, 0] - pts[_R_ANKLE, 0], pts[_R_FOOT, 1] - pts[_R_ANKLE, 1], 0.0]), prev_rf)
        self._prev_foot_dir["l"] = l_foot_dir.copy()
        self._prev_foot_dir["r"] = r_foot_dir.copy()
        pitch_l, pitch_r = np.clip(self._foot_pitch(pts) - self._neutral_foot_pitch, -np.pi / 7, np.pi / 7)
        r_l_foot = _frame_from_zx(np.array([0.0, 0.0, 1.0]), l_foot_dir) @ mink.SO3.from_y_radians(-pitch_l).as_matrix()
        r_r_foot = _frame_from_zx(np.array([0.0, 0.0, 1.0]), r_foot_dir) @ mink.SO3.from_y_radians(-pitch_r).as_matrix()
        p_l_toe = p_l_ank + r_l_foot @ np.array([self.robot_foot_len, 0.0, self.robot_toe_z - self.robot_ankle_z])
        p_r_toe = p_r_ank + r_r_foot @ np.array([self.robot_foot_len, 0.0, self.robot_toe_z - self.robot_ankle_z])

        # Leg link frames (+Z points from distal -> proximal along segment)
        r_l_thigh = _frame_from_zx(pts[_L_HIP] - pts[_L_KNEE], pelvis_fwd)
        r_l_shin = _frame_from_zx(pts[_L_KNEE] - pts[_L_ANKLE], pelvis_fwd)
        r_r_thigh = _frame_from_zx(pts[_R_HIP] - pts[_R_KNEE], pelvis_fwd)
        r_r_shin = _frame_from_zx(pts[_R_KNEE] - pts[_R_ANKLE], pelvis_fwd)

        # Shoulder site positions
        p_l_sh = _scale_pt(_L_SH, torso_scale, z_shift)
        p_r_sh = _scale_pt(_R_SH, torso_scale, z_shift)

        # Arm frames: both zarm_l4_joint and zarm_r4_joint have hinge axis +Y ([0, 1, 0]) with negative
        # flexion range, so elbow forward bend gives (f x u) along +Y without branch discontinuities.
        torso_left = r_torso[:, 1]

        def _arm_frames(side: str, sh_i: int, elb_i: int, wri_i: int) -> Tuple[np.ndarray, np.ndarray]:
            u = _norm(pts[sh_i] - pts[elb_i], np.array([0.0, 0.0, 1.0]))
            f = _norm(pts[elb_i] - pts[wri_i], u)
            hinge_raw = np.cross(f, u)
            bend_sin = float(np.linalg.norm(hinge_raw))
            w = float(np.clip((bend_sin - 0.12) / 0.23, 0.0, 1.0)) ** 2
            prev_y = self._prev_arm_y.get(side, torso_left)
            prev_orth = _norm(prev_y - float(np.dot(prev_y, u)) * u, torso_left)
            if float(np.dot(prev_orth, torso_left)) < 0.0 and bend_sin < 0.15:
                prev_orth = -prev_orth
            bend_y = hinge_raw / max(bend_sin, 1e-6) if bend_sin > 1e-6 else prev_orth
            y_hinge = _norm(w * bend_y + (1.0 - w) * prev_orth, torso_left)
            self._prev_arm_y[side] = y_hinge.copy()
            return _frame_from_zy(u, y_hinge), _frame_from_zy(f, y_hinge)

        r_l_uarm, r_l_farm = _arm_frames("l", _L_SH, _L_ELB, _L_WRI)
        r_r_uarm, r_r_farm = _arm_frames("r", _R_SH, _R_ELB, _R_WRI)

        def _se3(rot: np.ndarray, pos: np.ndarray) -> mink.SE3:
            return mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), pos)

        targets = {
            "waist_yaw_link": _se3(r_pelvis, p_pelvis),
            "base_link": _se3(r_torso, p_pelvis + r_torso @ np.array([0.0, 0.0, 0.22])),
            "site_left_shoulder": _se3(r_torso, p_l_sh),
            "site_right_shoulder": _se3(r_torso, p_r_sh),
            "leg_l3_link": _se3(r_l_thigh, p_l_hip),
            "leg_l4_link": _se3(r_l_shin, p_l_knee),
            "leg_l6_link": _se3(r_l_foot, p_l_ank),
            "toe_l6_front": _se3(r_l_foot, p_l_toe),
            "leg_r3_link": _se3(r_r_thigh, p_r_hip),
            "leg_r4_link": _se3(r_r_shin, p_r_knee),
            "leg_r6_link": _se3(r_r_foot, p_r_ank),
            "toe_r6_front": _se3(r_r_foot, p_r_toe),
        }
        for idx, ((side, sh, elb, wri), upper, forearm) in enumerate(zip(
            _ARM_SIDES, (r_l_uarm, r_r_uarm), (r_l_farm, r_r_farm)
        )):
            upper_local = r_torso.T @ upper
            forearm_local = r_torso.T @ forearm
            elbow_target = np.zeros(3)
            if self._wrist_offset is not None:
                head_delta = pts[wri] - pts[_HEAD]
                shoulder_delta = pts[wri] - pts[sh]
                arm_length = np.linalg.norm(pts[elb] - pts[sh]) + np.linalg.norm(pts[wri] - pts[elb])
                scale = self._arm_lengths[idx] / max(arm_length, 1e-6)
                # Use the nearer landmark more strongly when transferring hand placement.
                head_weight = np.linalg.norm(shoulder_delta) / max(
                    np.linalg.norm(shoulder_delta) + np.linalg.norm(head_delta), 1e-6,
                )
                wrist_from_shoulder = self._arm_anchors[idx] + scale * (r_torso.T @ shoulder_delta)
                wrist_from_head = self._arm_anchors[2] + scale * (r_torso.T @ head_delta)
                wrist_target = (1.0 - head_weight) * wrist_from_shoulder + head_weight * wrist_from_head
                elbow_target = wrist_target - forearm_local @ self._wrist_offset
            targets[f"zarm_{side}3_link"] = _se3(upper_local, np.zeros(3))
            targets[f"zarm_{side}4_link"] = _se3(forearm_local, elbow_target)
        return targets

    def _error_norm(self) -> float:
        return float(
            np.linalg.norm(
                np.concatenate([t.compute_error(self.configuration) for t in self.tasks])
            )
        )

    def retarget(self, motion: HumanMotionData) -> RobotTrajectoryData:
        """Retarget a HumanMotionData sequence (with keypoints_3d) onto Roban S17."""
        if motion.keypoints_3d is None or not len(motion.keypoints_3d) or motion.keypoints_3d.shape[1] < 24:
            raise ValueError("MinkHumanRetargeter requires at least one frame with 24 SMPL joints.")

        self._init_neutral_pose(apply_knee_flex=True)
        self._prev_arm_y.clear()
        self._prev_foot_dir.clear()
        k3 = np.asarray(motion.keypoints_3d, dtype=np.float64)
        t_len = k3.shape[0]
        self._neutral_foot_pitch = np.median(self._foot_pitch(k3), axis=0)
        leg_scale, torso_scale = self._compute_morph_scales(k3)

        # Ground robot feet around z=0 based on first-frame lowest foot pose
        l_foot_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "leg_l6_link")
        r_foot_bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "leg_r6_link")
        ground_z = float(self.cfg.ground_height_m)

        meta_clr = (motion.metadata or {}).get("flight_clearance_m")
        if meta_clr is not None and len(meta_clr) == t_len:
            human_clearance = np.asarray(meta_clr, dtype=np.float64)
        else:
            human_clearance, _, _ = estimate_smpl24_flight_clearance(k3, motion.fps)
        target_clearance = np.maximum(0.0, human_clearance * leg_scale)

        dt_ik = 1.0 / max(motion.fps, 1.0)
        qpos_seq = np.zeros((t_len, self.model.nq), dtype=np.float64)
        com_seq = np.zeros((t_len, 3), dtype=np.float64)
        ik_errors = np.zeros(t_len, dtype=np.float64)

        for t in range(t_len):
            targets = self._build_frame_targets(
                k3[t],
                leg_scale,
                torso_scale,
                ground_z,
                target_clearance_m=float(target_clearance[t]),
            )
            if t == 0:
                self._seed_arms(targets)
            self.prev_pose_task.set_target_from_configuration(self.configuration)
            for fname, se3 in targets.items():
                self.frame_tasks[fname].set_target(se3)

            n_iters = max(self.cfg.max_iter, 25 if t == 0 else self.cfg.max_iter)
            dt_step = dt_ik if t == 0 else (dt_ik / n_iters)
            prev_err = self._error_norm()
            for _ in range(n_iters):
                try:
                    vel = mink.solve_ik(
                        self.configuration,
                        self.tasks,
                        dt_step,
                        solver=self.cfg.solver,
                        damping=self.cfg.damping,
                        limits=self.limits,
                    )
                except mink.exceptions.NoSolutionFound:
                    vel = mink.solve_ik(
                        self.configuration,
                        self.tasks,
                        dt_step,
                        solver=self.cfg.solver,
                        damping=self.cfg.damping,
                        limits=self._base_limits,
                    )
                self.configuration.integrate_inplace(vel, dt_step)
                curr_err = self._error_norm()
                if prev_err - curr_err < 1e-5:
                    break
                prev_err = curr_err

            mj.mj_forward(self.model, self.configuration.data)
            qpos_seq[t] = self.configuration.data.qpos.copy()
            com_seq[t] = self.configuration.data.subtree_com[0].copy()
            ik_errors[t] = prev_err

        # Per-frame FK floor distance alignment preserving airborne arcs with strict non-penetration
        if self._floor_id >= 0 and self._robot_collision_geoms:
            min_dist = np.zeros(t_len, dtype=np.float64)
            for t in range(t_len):
                self.configuration.data.qpos[:] = qpos_seq[t]
                mj.mj_kinematics(self.model, self.configuration.data)
                min_dist[t] = min(
                    float(mj.mj_geomDistance(self.model, self.configuration.data, self._floor_id, g, 2.0, None))
                    for g in self._robot_collision_geoms
                )
            dz_raw = (ground_z + target_clearance) - min_dist
            dz_smooth = (
                gaussian_filter1d(dz_raw, sigma=1.0, mode="nearest") if t_len >= 5 else dz_raw
            )
            dz = np.maximum(dz_smooth, ground_z - min_dist)
            qpos_seq[:, 2] += dz
            com_seq[:, 2] += dz
        else:
            min_ank_z = []
            for t in range(t_len):
                self.configuration.data.qpos[:] = qpos_seq[t]
                mj.mj_forward(self.model, self.configuration.data)
                min_ank_z.append(
                    min(
                        float(self.configuration.data.xpos[l_foot_bid, 2]),
                        float(self.configuration.data.xpos[r_foot_bid, 2]),
                    )
                )
            z_offset = (ground_z + self.robot_ankle_above_sole) - float(np.percentile(min_ank_z, 5.0))
            qpos_seq[:, 2] += z_offset
            com_seq[:, 2] += z_offset

        root_pos = qpos_seq[:, :3].copy()
        # Convert MuJoCo wxyz -> xyzw (aligned to continuous hemisphere)
        root_rot = qpos_seq[:, [4, 5, 6, 3]].copy()
        for t in range(1, t_len):
            if np.dot(root_rot[t], root_rot[t - 1]) < 0.0:
                root_rot[t] = -root_rot[t]
        dof_pos = qpos_seq[:, 7:].copy()

        return RobotTrajectoryData(
            robot_name=self.robot_spec.name,
            fps=float(motion.fps),
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
            joint_names=list(self.joint_names),
            quat_order="xyzw",
            foot_contact=motion.foot_contact.copy() if motion.foot_contact is not None else None,
            com_pos=com_seq,
            metadata={
                "retarget_backend": "mink_ik",
                "solver": self.cfg.solver,
                "use_collision_avoidance": bool(self.cfg.use_collision_avoidance),
                "min_knee_angle_rad": float(self.cfg.min_knee_angle_rad),
                "leg_scale": leg_scale,
                "torso_scale": torso_scale,
                "mean_ik_error": float(np.mean(ik_errors)),
                "arm_velocity_limits_deferred": self.defer_arm_velocity_limits,
                "target_ground_clearance_m": target_clearance.astype(np.float64).tolist(),
                "source_motion_metadata": motion.metadata,
            },
        )
