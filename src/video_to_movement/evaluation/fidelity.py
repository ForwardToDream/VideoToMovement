"""Time-aligned human-to-robot pose error on shared landmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from video_to_movement.common import (
    HumanMotionData,
    RobotTrajectoryData,
    load_robot_config,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    require_joint_order,
)


def _summary(values: np.ndarray, times: np.ndarray) -> dict:
    valid = np.isfinite(values)
    scores = values[valid]
    if not len(scores):
        return {"sample_count": 0, "mean": None, "p95": None, "worst": None, "worst_at_s": None}
    worst = int(np.argmax(scores))
    return {
        "sample_count": int(len(scores)),
        "mean": float(np.mean(scores)),
        "p95": float(np.percentile(scores, 95)),
        "worst": float(scores[worst]),
        "worst_at_s": float(times[valid][worst]),
    }


def _resample(values: np.ndarray, fps: float, times: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.repeat(values, len(times), axis=0)
    return interp1d(np.arange(len(values)) / fps, values, axis=0)(times)


def _angle_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    similarity = np.full_like(norm, np.nan, dtype=float)
    np.divide(np.sum(left * right, axis=-1), norm, out=similarity, where=norm > 1e-8)
    return np.rad2deg(np.arccos(np.clip(similarity, -1.0, 1.0)))


def _pitch_deg(direction: np.ndarray) -> np.ndarray:
    pitch = np.rad2deg(np.arctan2(direction[..., 2], np.linalg.norm(direction[..., :2], axis=-1)))
    return np.where(np.linalg.norm(direction, axis=-1) > 1e-8, pitch, np.nan)


def _locomotion_fidelity(
    human_pts: np.ndarray,
    robot_root_xy: np.ndarray,
    times: np.ndarray,
    nominal_leg_length_m: float,
) -> tuple[float | None, float | None, float | None]:
    """Compute leg-scaled horizontal range ratio, low-freq velocity correlation, and human-XY RMSE."""
    m = len(times)
    if m < 5:
        return None, None, None
    h_xy = np.asarray(human_pts[:, 0, :2], dtype=np.float64)
    r_xy = np.asarray(robot_root_xy, dtype=np.float64)
    finite = np.all(np.isfinite(h_xy), axis=1) & np.all(np.isfinite(r_xy), axis=1)
    if int(np.sum(finite)) < 5:
        return None, None, None

    h_leg = float(np.nanmedian(human_pts[:, 0, 2] - 0.5 * (human_pts[:, 7, 2] + human_pts[:, 8, 2])))
    leg_scale = float(np.clip(nominal_leg_length_m / max(h_leg, 0.35), 0.55, 1.15))

    dt = float(np.median(np.diff(times)))
    if dt <= 1e-6:
        return None, None, None
    # Reject isolated single-frame monocular explosion spikes via MAD speed filter
    h_raw_spd = np.linalg.norm(np.gradient(h_xy, dt, axis=0), axis=1)
    spd_med = float(np.nanmedian(h_raw_spd[finite]))
    spd_mad = float(np.nanmedian(np.abs(h_raw_spd[finite] - spd_med)))
    jump_cap = max(2.5, spd_med + 5.0 * max(spd_mad, 0.25) + 1.5)
    valid = finite & (h_raw_spd <= jump_cap)
    if int(np.sum(valid)) < 5:
        valid = finite

    # Reconstruct jump-clamped leg-scaled human XY path for origin-aligned position RMSE
    h_scaled = h_xy * leg_scale
    dh = np.diff(h_scaled, axis=0)
    dh_spd = np.linalg.norm(dh, axis=1) / dt
    dh_scale = np.where(dh_spd > jump_cap, jump_cap / np.maximum(dh_spd, 1e-6), 1.0)
    h_clean = np.vstack([np.zeros((1, 2), dtype=np.float64), np.cumsum(dh * dh_scale[:, None], axis=0)])
    r_rel = r_xy - r_xy[0]
    human_xy_rmse_m = float(np.sqrt(np.mean(np.sum((r_rel[valid] - h_clean[valid]) ** 2, axis=1))))

    h_v = h_scaled[valid]
    r_v = r_xy[valid]
    h_span = float(
        np.hypot(
            np.percentile(h_v[:, 0], 98.0) - np.percentile(h_v[:, 0], 2.0),
            np.percentile(h_v[:, 1], 98.0) - np.percentile(h_v[:, 1], 2.0),
        )
    )
    if h_span < 0.20:
        return None, None, human_xy_rmse_m
    r_span = float(
        np.hypot(
            np.percentile(r_v[:, 0], 98.0) - np.percentile(r_v[:, 0], 2.0),
            np.percentile(r_v[:, 1], 98.0) - np.percentile(r_v[:, 1], 2.0),
        )
    )
    range_ratio = float(r_span / h_span)

    sigma = max(1.0, 0.15 / dt)
    vh = np.gradient(gaussian_filter1d(h_clean, sigma=sigma, axis=0, mode="nearest"), dt, axis=0)[valid]
    vr = np.gradient(gaussian_filter1d(r_xy, sigma=sigma, axis=0, mode="nearest"), dt, axis=0)[valid]
    vh_rms = float(np.sqrt(np.mean(np.sum(vh * vh, axis=1))))
    if vh_rms < 0.05:
        return range_ratio, None, human_xy_rmse_m
    denom = float(np.linalg.norm(vh) * np.linalg.norm(vr))
    vel_corr = float(np.sum(vh * vr) / denom) if denom > 1e-8 else 0.0
    return range_ratio, vel_corr, human_xy_rmse_m


def _rotate_z(vecs: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Rotate (..., 3) vectors around +Z by per-frame yaw angles (T,)."""
    c = np.cos(yaw)
    s = np.sin(yaw)
    while c.ndim < vecs.ndim - 1:
        c = c[..., None]
        s = s[..., None]
    out = np.asarray(vecs, dtype=np.float64).copy()
    out[..., 0] = c * vecs[..., 0] - s * vecs[..., 1]
    out[..., 1] = s * vecs[..., 0] + c * vecs[..., 1]
    return out


def _human_pelvis_yaw(h: np.ndarray) -> np.ndarray:
    """Extract per-frame pelvis heading yaw from SMPL-24 hip left-right vector."""
    hip_lr = h[:, 1, :2] - h[:, 2, :2]
    fwd_x, fwd_y = hip_lr[:, 1], -hip_lr[:, 0]
    return np.arctan2(fwd_y, fwd_x)


def _robot_landmarks(mj, model, config, traj, times):
    landmarks = config.pose_landmarks
    data = mj.MjData(model)
    names = [joint["name"] for joint in config.joints]
    require_joint_order(traj, names)
    joint_ids = [model.joint(name).id for name in names]
    qpos_indices = model.jnt_qposadr[joint_ids]
    rotations = traj.root_rot
    if traj.quat_order == "wxyz":
        rotations = quat_wxyz_to_xyzw(rotations)
    if len(rotations) > 1:
        rotations = Slerp(np.arange(len(rotations)) / traj.fps, Rotation.from_quat(rotations))(times).as_quat()
    else:
        rotations = np.repeat(rotations, len(times), axis=0)
    rotations_wxyz = quat_xyzw_to_wxyz(rotations)

    def body_ids(names):
        return [model.body(name).id for name in names]

    torso, head = body_ids((landmarks.torso, landmarks.head))
    pelvis = model.body(landmarks.pelvis).id if landmarks.pelvis else torso
    shoulder = body_ids(landmarks.shoulders)
    elbow = body_ids(landmarks.forearms)
    ankle = body_ids(landmarks.ankles)
    toe = body_ids(landmarks.toes)
    hip = body_ids(landmarks.hips) if landmarks.hips else None
    knee = body_ids(landmarks.knees) if landmarks.knees else None
    floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "floor")
    feet = [
        [
            geom for geom in range(model.ngeom)
            if model.geom_bodyid[geom] in {a, t} and (model.geom_contype[geom] or model.geom_conaffinity[geom])
        ]
        for a, t in zip(ankle, toe)
    ]
    wrist_vectors = []
    forearms = []
    torso_up = []
    foot_vectors = []
    thighs = []
    shins = []
    pelvis_yaws = []
    clearance = np.full((len(times), 2), np.nan)
    for idx, (position, rotation_wxyz, joints) in enumerate(zip(
        _resample(traj.root_pos, traj.fps, times), rotations_wxyz, _resample(traj.dof_pos, traj.fps, times)
    )):
        data.qpos[:3] = position
        data.qpos[3:7] = rotation_wxyz
        data.qpos[qpos_indices] = joints
        mj.mj_kinematics(model, data)
        forearm = data.xmat[elbow].reshape(-1, 3, 3) @ landmarks.wrist_offset_local_m
        length = np.linalg.norm(data.xpos[elbow] - data.xpos[shoulder], axis=1)
        length += np.linalg.norm(forearm, axis=1)
        wrist_vectors.append((data.xpos[elbow] + forearm - data.xpos[head]) / length[:, None])
        forearms.append(forearm)
        torso_up.append(data.xmat[torso].reshape(3, 3)[:, 2].copy())
        R_pel = data.xmat[pelvis].reshape(3, 3)
        pelvis_yaws.append(float(np.arctan2(R_pel[1, 0], R_pel[0, 0])))
        if hip is not None and knee is not None:
            thighs.append(data.xpos[knee] - data.xpos[hip])
            shins.append(data.xpos[ankle] - data.xpos[knee])
        foot_diff = data.xpos[toe] - data.xpos[ankle]
        foot_norms = np.linalg.norm(foot_diff, axis=1, keepdims=True)
        foot_fwd = np.stack([data.xmat[a].reshape(3, 3)[:, 0] for a in ankle], axis=0)
        foot_vectors.append(np.where(foot_norms > 1e-4, foot_diff, foot_fwd))
        if floor >= 0:
            for side, geoms in enumerate(feet):
                if geoms:
                    clearance[idx, side] = 1000 * min(
                        mj.mj_geomDistance(model, data, floor, geom, 2.0, None) for geom in geoms
                    )
    return (
        np.asarray(wrist_vectors),
        np.asarray(forearms),
        np.asarray(torso_up),
        np.asarray(foot_vectors),
        clearance,
        np.asarray(pelvis_yaws, dtype=np.float64),
        np.asarray(thighs) if thighs else None,
        np.asarray(shins) if shins else None,
    )


def compute_motion_fidelity(
    human: HumanMotionData,
    retargeted: RobotTrajectoryData | None,
    optimized: RobotTrajectoryData,
    robot_config_path: str | Path,
    *,
    extra: dict[str, RobotTrajectoryData] | None = None,
) -> dict:
    """Compare robot trajectories to cached SMPL-24 at shared output timestamps."""
    points = human.keypoints_3d
    if points is None or points.ndim != 3 or not len(points) or points.shape[1] < 24:
        return {"status": "unavailable", "reason": "SMPL-24 keypoints unavailable"}
    config = load_robot_config(robot_config_path)
    if config.mjcf_xml is None or config.pose_landmarks is None:
        return {"status": "unavailable", "reason": "Robot pose landmarks unavailable"}

    import mujoco as mj

    stages: list[tuple[str, RobotTrajectoryData]] = []
    if retargeted is not None:
        stages.append(("retargeted", retargeted))
    stages.append(("optimized", optimized))
    if extra:
        stages.extend(extra.items())

    model = mj.MjModel.from_xml_path(str(config.mjcf_xml))
    duration = min(
        [(len(points) - 1) / human.fps]
        + [(len(tr.dof_pos) - 1) / tr.fps for _, tr in stages]
    )
    times = np.arange(len(optimized.dof_pos)) / optimized.fps
    times = times[times <= duration]
    if not len(times):
        return {"status": "unavailable", "reason": "No overlapping timestamps"}
    h = _resample(points, human.fps, times)
    h_yaw = _human_pelvis_yaw(h)
    forearm_local = _rotate_z(h[:, [20, 21]] - h[:, [18, 19]], -h_yaw)
    thigh_local = _rotate_z(h[:, [4, 5]] - h[:, [1, 2]], -h_yaw)
    shin_local = _rotate_z(h[:, [7, 8]] - h[:, [4, 5]], -h_yaw)
    h_knee_deg = _angle_deg(thigh_local, shin_local)
    length = np.linalg.norm(forearm_local, axis=-1) + np.linalg.norm(h[:, [18, 19]] - h[:, [16, 17]], axis=-1)
    length = np.where(length > 1e-8, length, np.nan)
    wrist_local = _rotate_z((h[:, [20, 21]] - h[:, 15, None]) / length[..., None], -h_yaw)
    torso_up_local = _rotate_z(h[:, 12] - h[:, 3], -h_yaw)
    pitch = _pitch_deg(h[:, [10, 11]] - h[:, [7, 8]])
    contact = None
    if human.foot_contact is not None and human.foot_contact.shape == (len(points), 2):
        idx_h = np.clip(np.rint(times * human.fps).astype(int), 0, len(points) - 1)
        contact = human.foot_contact[idx_h] > 0.5
    nominal_leg = (
        float(config.kinodynamic_geometry.nominal_leg_length_m)
        if config.kinodynamic_geometry is not None
        else 0.725
    )
    result = {"status": "measured", "fps": optimized.fps, "sample_count": int(len(times))}
    for name, trajectory in stages:
        (
            r_wrist,
            r_forearm,
            r_torso,
            r_foot,
            clearance,
            r_yaw,
            r_thigh,
            r_shin,
        ) = _robot_landmarks(mj, model, config, trajectory, times)
        r_root_xy = _resample(trajectory.root_pos[:, :2], trajectory.fps, times)
        xy_range_ratio, xy_vel_corr, human_xy_rmse_m = _locomotion_fidelity(
            h, r_root_xy, times, nominal_leg
        )
        angles = _angle_deg(forearm_local, _rotate_z(r_forearm, -r_yaw))
        wrist_error = np.linalg.norm(wrist_local - _rotate_z(r_wrist, -r_yaw), axis=-1)
        torso_err = _angle_deg(torso_up_local, _rotate_z(r_torso, -r_yaw))
        thigh_err = (
            _angle_deg(thigh_local, _rotate_z(r_thigh, -r_yaw)) if r_thigh is not None else None
        )
        shin_err = (
            _angle_deg(shin_local, _rotate_z(r_shin, -r_yaw)) if r_shin is not None else None
        )
        knee_err = (
            np.abs(_angle_deg(r_thigh, r_shin) - h_knee_deg)
            if (r_thigh is not None and r_shin is not None)
            else None
        )
        pitch_delta = _pitch_deg(r_foot) - pitch
        stage = {
            "torso_up_error_deg": _summary(torso_err, times),
            "root_xy_range_ratio": xy_range_ratio,
            "root_xy_vel_corr": xy_vel_corr,
            "human_xy_rmse_m": human_xy_rmse_m,
        }
        for side, label in enumerate(("left", "right")):
            offset = pitch_delta[:, side]
            if np.any(np.isfinite(offset)):
                offset = offset - np.nanmedian(offset)
            side_dict = {
                "wrist_head_vector_error_arm_lengths": _summary(wrist_error[:, side], times),
                "forearm_direction_error_deg": _summary(angles[:, side], times),
                "foot_pitch_change_error_deg": _summary(np.abs(offset), times),
                "foot_clearance_mm": _summary(clearance[:, side], times),
                "stance_clearance_mm": (
                    _summary(clearance[contact[:, side], side], times[contact[:, side]])
                    if contact is not None else None
                ),
            }
            if thigh_err is not None and shin_err is not None and knee_err is not None:
                side_dict["thigh_direction_error_deg"] = _summary(thigh_err[:, side], times)
                side_dict["shin_direction_error_deg"] = _summary(shin_err[:, side], times)
                side_dict["knee_angle_error_deg"] = _summary(knee_err[:, side], times)
            stage[label] = side_dict
        result[name] = stage
    return result
