"""Serialization helpers for RobotTrajectoryData (.pkl and .npz)."""

from __future__ import annotations

from dataclasses import replace
import json
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np

from .schemas import RobotTrajectoryData


def validate_robot_trajectory(traj: RobotTrajectoryData) -> None:
    """Validate shapes, quaternion normalization, and numerical finiteness."""
    if traj.fps <= 0:
        raise ValueError(f"fps must be > 0, got {traj.fps}")
    if traj.quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"Unsupported quat_order={traj.quat_order!r}")

    rp = np.asarray(traj.root_pos)
    rr = np.asarray(traj.root_rot)
    dp = np.asarray(traj.dof_pos)
    if rp.ndim != 2 or rp.shape[1] != 3:
        raise ValueError(f"root_pos must have shape (T, 3), got {rp.shape}")
    t_len = rp.shape[0]
    if t_len == 0:
        raise ValueError("RobotTrajectoryData cannot be empty")
    if rr.shape != (t_len, 4):
        raise ValueError(f"root_rot must have shape ({t_len}, 4), got {rr.shape}")
    if dp.ndim != 2 or dp.shape[0] != t_len:
        raise ValueError(f"dof_pos must have shape ({t_len}, N_dof), got {dp.shape}")

    for name, arr in (("root_pos", rp), ("root_rot", rr), ("dof_pos", dp)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}")

    norms = np.linalg.norm(rr, axis=1)
    if np.any(np.abs(norms - 1.0) > 1e-2):
        raise ValueError("root_rot quaternions must be unit length")

    if traj.joint_names and len(traj.joint_names) != dp.shape[1]:
        raise ValueError(
            f"joint_names length {len(traj.joint_names)} != dof_pos width {dp.shape[1]}"
        )
    for opt_name, expected in (
        ("dof_vel", dp.shape),
        ("dof_acc", dp.shape),
        ("foot_contact", (t_len, 2)),
        ("com_pos", (t_len, 3)),
    ):
        val = getattr(traj, opt_name)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.shape != expected:
            raise ValueError(f"{opt_name} must have shape {expected}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {opt_name}")


def slice_robot_trajectory(
    traj: RobotTrajectoryData,
    start: int,
    end: int | None = None,
) -> RobotTrajectoryData:
    """Slice every per-frame field of RobotTrajectoryData consistently."""
    t_len = int(traj.root_pos.shape[0])
    s = max(0, int(start))
    e = t_len if end is None else min(t_len, int(end))
    if e <= s:
        raise ValueError(f"Empty trajectory slice [{start}:{end}] for length {t_len}")
    return replace(
        traj,
        root_pos=traj.root_pos[s:e],
        root_rot=traj.root_rot[s:e],
        dof_pos=traj.dof_pos[s:e],
        dof_vel=traj.dof_vel[s:e] if traj.dof_vel is not None else None,
        dof_acc=traj.dof_acc[s:e] if traj.dof_acc is not None else None,
        foot_contact=traj.foot_contact[s:e] if traj.foot_contact is not None else None,
        com_pos=traj.com_pos[s:e] if traj.com_pos is not None else None,
    )


def save_trajectory_pkl(traj: RobotTrajectoryData, path: str | Path) -> Path:
    """Save a Leju-GMR-compatible trajectory pickle."""
    validate_robot_trajectory(traj)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "fps": float(traj.fps),
        "robot": traj.robot_name,
        "quat_order": traj.quat_order,
        "root_pos": np.asarray(traj.root_pos, dtype=np.float64),
        "root_rot": np.asarray(traj.root_rot, dtype=np.float64),
        "dof_pos": np.asarray(traj.dof_pos, dtype=np.float64),
        "joint_names": list(traj.joint_names),
        "local_body_pos": None,
        "link_body_list": None,
        "metadata": dict(traj.metadata),
    }
    if traj.dof_vel is not None:
        payload["dof_vel"] = np.asarray(traj.dof_vel, dtype=np.float64)
    if traj.dof_acc is not None:
        payload["dof_acc"] = np.asarray(traj.dof_acc, dtype=np.float64)
    if traj.foot_contact is not None:
        payload["foot_contact"] = np.asarray(traj.foot_contact, dtype=np.float32)
    if traj.com_pos is not None:
        payload["com_pos"] = np.asarray(traj.com_pos, dtype=np.float64)
    with out_path.open("wb") as f:
        pickle.dump(payload, f)
    return out_path


def save_robot_trajectory(traj: RobotTrajectoryData, path: str | Path) -> Path:
    """Save RobotTrajectoryData as leju-gmr compatible .pkl or .npz."""
    out_path = Path(path)
    if out_path.suffix.lower() == ".pkl":
        return save_trajectory_pkl(traj, out_path)
    validate_robot_trajectory(traj)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    npz_payload: Dict[str, Any] = {
        "robot_name": np.array(str(traj.robot_name)),
        "fps": np.array(float(traj.fps), dtype=np.float64),
        "quat_order": np.array(str(traj.quat_order)),
        "joint_names": np.array(list(traj.joint_names)),
        "root_pos": np.asarray(traj.root_pos, dtype=np.float64),
        "root_rot": np.asarray(traj.root_rot, dtype=np.float64),
        "dof_pos": np.asarray(traj.dof_pos, dtype=np.float64),
        "metadata_json": np.array(json.dumps(traj.metadata, ensure_ascii=False)),
    }
    for opt in ("dof_vel", "dof_acc", "foot_contact", "com_pos"):
        val = getattr(traj, opt)
        if val is not None:
            npz_payload[opt] = np.asarray(val, dtype=np.float64)
    np.savez_compressed(out_path, **npz_payload)
    return out_path


def load_trajectory_pkl(path: str | Path) -> RobotTrajectoryData:
    """Load a trusted trajectory pickle, including historical exports."""
    in_path = Path(path)
    with in_path.open("rb") as f:
        d = pickle.load(f)
    traj = RobotTrajectoryData(
        robot_name=str(d.get("robot", "roban_s17")),
        fps=float(d["fps"]),
        root_pos=np.asarray(d["root_pos"], dtype=np.float64),
        root_rot=np.asarray(d["root_rot"], dtype=np.float64),
        dof_pos=np.asarray(d["dof_pos"], dtype=np.float64),
        joint_names=list(d.get("joint_names", [])),
        quat_order=str(d.get("quat_order", "xyzw")),
        dof_vel=np.asarray(d["dof_vel"], dtype=np.float64) if d.get("dof_vel") is not None else None,
        dof_acc=np.asarray(d["dof_acc"], dtype=np.float64) if d.get("dof_acc") is not None else None,
        foot_contact=np.asarray(d["foot_contact"], dtype=np.float32) if d.get("foot_contact") is not None else None,
        com_pos=np.asarray(d["com_pos"], dtype=np.float64) if d.get("com_pos") is not None else None,
        metadata=dict(d.get("metadata", {})),
    )
    validate_robot_trajectory(traj)
    return traj


def load_robot_trajectory(path: str | Path) -> RobotTrajectoryData:
    """Load RobotTrajectoryData from .pkl or .npz."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"RobotTrajectoryData file not found: {in_path}")

    if in_path.suffix.lower() == ".pkl":
        return load_trajectory_pkl(in_path)

    with np.load(in_path, allow_pickle=False) as data:
        traj = RobotTrajectoryData(
            robot_name=str(data["robot_name"].item()),
            fps=float(data["fps"].item()),
            root_pos=np.array(data["root_pos"], dtype=np.float64),
            root_rot=np.array(data["root_rot"], dtype=np.float64),
            dof_pos=np.array(data["dof_pos"], dtype=np.float64),
            joint_names=[str(x) for x in data["joint_names"].tolist()] if "joint_names" in data else [],
            quat_order=str(data["quat_order"].item()) if "quat_order" in data else "xyzw",
            dof_vel=np.array(data["dof_vel"], dtype=np.float64) if "dof_vel" in data else None,
            dof_acc=np.array(data["dof_acc"], dtype=np.float64) if "dof_acc" in data else None,
            foot_contact=np.array(data["foot_contact"], dtype=np.float32) if "foot_contact" in data else None,
            com_pos=np.array(data["com_pos"], dtype=np.float64) if "com_pos" in data else None,
            metadata=json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {},
        )
    validate_robot_trajectory(traj)
    return traj
