"""Time-aligned human-to-robot pose error on shared landmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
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
    shoulder = body_ids(landmarks.shoulders)
    elbow = body_ids(landmarks.forearms)
    ankle = body_ids(landmarks.ankles)
    toe = body_ids(landmarks.toes)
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
    return tuple(np.asarray(x) for x in (wrist_vectors, forearms, torso_up, foot_vectors, clearance))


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
    forearm = h[:, [20, 21]] - h[:, [18, 19]]
    length = np.linalg.norm(forearm, axis=-1) + np.linalg.norm(h[:, [18, 19]] - h[:, [16, 17]], axis=-1)
    length = np.where(length > 1e-8, length, np.nan)
    wrist = (h[:, [20, 21]] - h[:, 15, None]) / length[..., None]
    pitch = _pitch_deg(h[:, [10, 11]] - h[:, [7, 8]])
    contact = None
    if human.foot_contact is not None and human.foot_contact.shape == (len(points), 2):
        idx_h = np.clip(np.rint(times * human.fps).astype(int), 0, len(points) - 1)
        contact = human.foot_contact[idx_h] > 0.5
    result = {"status": "measured", "fps": optimized.fps, "sample_count": int(len(times))}
    for name, trajectory in stages:
        r_wrist, r_forearm, r_torso, r_foot, clearance = _robot_landmarks(mj, model, config, trajectory, times)
        angles = _angle_deg(forearm, r_forearm)
        wrist_error = np.linalg.norm(wrist - r_wrist, axis=-1)
        pitch_delta = _pitch_deg(r_foot) - pitch
        stage = {"torso_up_error_deg": _summary(_angle_deg(h[:, 12] - h[:, 3], r_torso), times)}
        for side, label in enumerate(("left", "right")):
            offset = pitch_delta[:, side]
            if np.any(np.isfinite(offset)):
                offset = offset - np.nanmedian(offset)
            stage[label] = {
                "wrist_head_vector_error_arm_lengths": _summary(wrist_error[:, side], times),
                "forearm_direction_error_deg": _summary(angles[:, side], times),
                "foot_pitch_change_error_deg": _summary(np.abs(offset), times),
                "foot_clearance_mm": _summary(clearance[:, side], times),
                "stance_clearance_mm": (
                    _summary(clearance[contact[:, side], side], times[contact[:, side]])
                    if contact is not None else None
                ),
            }
        result[name] = stage
    return result
