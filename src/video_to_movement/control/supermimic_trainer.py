"""Formal SuperMimic GenCoord RL training, universal ONNX export, and GPU evaluation."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from video_to_movement.common import (
    RobotConfig,
    RobotTrajectoryData,
    load_robot_config,
    load_robot_trajectory,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    require_joint_order,
)

from .config import ControlConfig, load_control_config

if TYPE_CHECKING:
    import mujoco as mj

MODEL_PRESETS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "compact": {
        "dynamics_hidden_dims": (512, 512, 512),
        "actor_hidden_dims": (512, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
    "medium": {
        "dynamics_hidden_dims": (1024, 1024, 1024),
        "actor_hidden_dims": (1024, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
    "upstream": {
        "dynamics_hidden_dims": (2048, 2048, 2048),
        "actor_hidden_dims": (2048, 1024, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
}


@dataclass(frozen=True)
class SuperMimicTrainConfig:
    """Hyperparameters for one SuperMimic GenCoord GPU training run."""

    iterations: int | None = None
    num_envs: int | None = None
    horizon: int | None = None
    actor_obs: str | None = None
    history_length: int | None = None
    model_size: str | None = None
    log_interval: int = 250
    seed: int = 42
    device: str = "cuda:0"


@dataclass(frozen=True)
class MotionDatasetEntry:
    """One validated robot reference trajectory with source & train/test/audit split."""

    name: str
    source: str
    split: str
    trajectory_path: Path
    trajectory: RobotTrajectoryData
    vision_motion_path: Path | None = None


def load_motion_dataset_from_batch(
    batch_path: str | Path,
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    *,
    holdout_every: int = 4,
) -> Tuple[List[MotionDatasetEntry], str]:
    """Load feasible trajectories from a pipeline batch-*.json with deterministic per-source split."""
    batch_file = Path(batch_path)
    digest = hashlib.sha256()
    for p in (batch_file, ctrl_cfg.mjcf_xml):
        digest.update(p.read_bytes())

    entries: List[MotionDatasetEntry] = []
    hz = float(ctrl_cfg.rl_tracker.control_freq_hz)
    raw = json.loads(batch_file.read_text(encoding="utf-8"))
    for row in raw["runs"]:
        if row.get("status") != "succeeded":
            continue
        run_dir = Path(row["run_dir"])
        traj_path = run_dir / "trajectory_opt/optimized.pkl"
        digest.update(traj_path.read_bytes())
        traj = load_robot_trajectory(traj_path)
        require_joint_order(traj, robot_cfg.xml_order)
        if not np.isclose(traj.fps, hz) or len(traj.root_pos) < 2 or traj.robot_name != ctrl_cfg.robot:
            raise ValueError(f"Incompatible reference trajectory for RL training: {traj_path}")
        vision_src = row.get("vision_source") or {}
        source = Path(vision_src.get("entry_dir", "default")).parent.name
        split = (
            "train"
            if (row.get("physical_feasibility") or {}).get("status") == "passed"
            else "audit"
        )
        vision_motion = run_dir / "vision/motion.npz"
        entries.append(
            MotionDatasetEntry(
                name=str(row["clip"]),
                source=source,
                split=split,
                trajectory_path=traj_path,
                trajectory=traj,
                vision_motion_path=vision_motion if vision_motion.is_file() else None,
            )
        )

    if len({e.name for e in entries}) != len(entries):
        raise ValueError(f"Duplicate clip names in batch: {batch_file}")

    if holdout_every > 0:
        updated: Dict[str, str] = {}
        for source in {e.source for e in entries}:
            group = sorted(
                (e for e in entries if e.split == "train" and e.source == source),
                key=lambda e: e.name,
            )
            if len(group) > 1:
                for held in group[::-holdout_every]:
                    updated[held.name] = "test"
        entries = [
            replace(e, split=updated.get(e.name, e.split))
            for e in entries
        ]

    if not any(e.split == "train" for e in entries):
        raise ValueError(f"No eligible training trajectories in {batch_file}")
    return entries, digest.hexdigest()


def _freeze_mjcf_model(src_mjcf: Path, model_dir: Path) -> Dict[str, str]:
    """Copy MJCF XML and all referenced mesh/texture assets into model_dir with portable paths."""
    src = Path(src_mjcf).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Robot MJCF not found: {src_mjcf}")
    source_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    tree = ET.parse(src)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir_raw = compiler.get("meshdir", "") if compiler is not None else ""
    mesh_src_root = (src.parent / meshdir_raw).resolve() if meshdir_raw else src.parent

    model_dir.mkdir(parents=True, exist_ok=True)
    meshes_dst_dir = model_dir / "meshes"
    copied_meshes = False
    for elem in root.iter("mesh"):
        f_attr = elem.get("file")
        if not f_attr:
            continue
        asset_src = (mesh_src_root / f_attr).resolve()
        if not asset_src.is_file():
            raise FileNotFoundError(f"Referenced MJCF mesh asset not found: {asset_src}")
        asset_dst = meshes_dst_dir / Path(f_attr).name
        asset_dst.parent.mkdir(parents=True, exist_ok=True)
        if asset_src != asset_dst.resolve():
            shutil.copyfile(asset_src, asset_dst)
        elem.set("file", asset_dst.name)
        copied_meshes = True

    if copied_meshes:
        if compiler is None:
            compiler = ET.Element("compiler")
            root.insert(0, compiler)
        compiler.set("meshdir", "meshes/")

    dst_xml = model_dir / src.name
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
    archived_sha = hashlib.sha256(dst_xml.read_bytes()).hexdigest()
    return {
        "mjcf_xml": dst_xml.name,
        "mjcf_sha256": archived_sha,
        "source_mjcf_sha256": source_sha,
    }


def archive_rl_dataset_snapshot(
    entries: Sequence[MotionDatasetEntry],
    run_dir: str | Path,
    *,
    mjcf_xml: str | Path | None = None,
    robot_cfg_path: str | Path | None = None,
    control_cfg_path: str | Path | None = None,
) -> Dict[str, object]:
    """Freeze reference trajectories, vision motions, robot MJCF model, and YAML configs inside run_dir."""
    out = Path(run_dir)
    dataset_dir = out / "dataset"
    clips_dir = dataset_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    manifest_clips: List[Dict[str, object]] = []
    for entry in entries:
        cdir = clips_dir / entry.name
        cdir.mkdir(parents=True, exist_ok=True)
        traj_dst = cdir / entry.trajectory_path.name
        if entry.trajectory_path.is_file():
            if entry.trajectory_path.resolve() != traj_dst.resolve():
                shutil.copyfile(entry.trajectory_path, traj_dst)
        else:
            from video_to_movement.common import save_robot_trajectory

            traj_dst = cdir / "optimized.npz"
            save_robot_trajectory(entry.trajectory, traj_dst)

        vis_rel: str | None = None
        if entry.vision_motion_path is not None and entry.vision_motion_path.is_file():
            vis_dst = cdir / "vision_motion.npz"
            if entry.vision_motion_path.resolve() != vis_dst.resolve():
                shutil.copyfile(entry.vision_motion_path, vis_dst)
            vis_rel = vis_dst.relative_to(out).as_posix()

        manifest_clips.append(
            {
                "clip": entry.name,
                "source": entry.source,
                "split": entry.split,
                "trajectory": traj_dst.relative_to(out).as_posix(),
                "trajectory_sha256": hashlib.sha256(traj_dst.read_bytes()).hexdigest(),
                "vision_motion": vis_rel,
            }
        )

    # Freeze MJCF XML + meshes inside run_dir/model/ so archived runs are relocatable & tamper-checked.
    resolved_mjcf: Path | None = Path(mjcf_xml) if mjcf_xml is not None else None
    if resolved_mjcf is None and robot_cfg_path is not None and Path(robot_cfg_path).is_file():
        resolved_mjcf = load_robot_config(robot_cfg_path).mjcf_xml
    model_snapshot: Dict[str, str] | None = None
    if resolved_mjcf is not None and resolved_mjcf.is_file():
        frozen = _freeze_mjcf_model(resolved_mjcf, out / "model")
        model_snapshot = {
            "mjcf_xml": (Path("model") / frozen["mjcf_xml"]).as_posix(),
            "mjcf_sha256": frozen["mjcf_sha256"],
            "source_mjcf_sha256": frozen["source_mjcf_sha256"],
        }

    manifest_path = dataset_dir / "manifest.json"
    manifest_payload: Dict[str, object] = {
        "schema_version": 2,
        "model_snapshot": model_snapshot,
        "clips": manifest_clips,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    config_snapshot: Dict[str, str | None] = {"robot": None, "control": None}
    cfg_dir = out / "config"
    if robot_cfg_path is not None and Path(robot_cfg_path).is_file():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        dst_r = cfg_dir / "robot.yaml"
        if model_snapshot is not None:
            raw_r = yaml.safe_load(Path(robot_cfg_path).read_text(encoding="utf-8")) or {}
            if isinstance(raw_r.get("robot"), dict):
                raw_r["robot"]["mjcf_xml"] = f"../{model_snapshot['mjcf_xml']}"
            dst_r.write_text(yaml.safe_dump(raw_r, sort_keys=False), encoding="utf-8")
        else:
            shutil.copyfile(robot_cfg_path, dst_r)
        config_snapshot["robot"] = dst_r.relative_to(out).as_posix()
    if control_cfg_path is not None and Path(control_cfg_path).is_file():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        dst_c = cfg_dir / "control.yaml"
        shutil.copyfile(control_cfg_path, dst_c)
        config_snapshot["control"] = dst_c.relative_to(out).as_posix()

    return {
        "dataset_manifest": manifest_path.relative_to(out).as_posix(),
        "config_snapshot": config_snapshot,
        "model_snapshot": model_snapshot,
    }


def load_motion_dataset_from_archive(
    run_dir: str | Path,
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
) -> List[MotionDatasetEntry] | None:
    """Reload immutable dataset entries frozen inside a training run directory, if present."""
    run = Path(run_dir)
    manifest_path = run / "dataset" / "manifest.json"
    if not manifest_path.is_file():
        return None
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: List[MotionDatasetEntry] = []
    for item in raw.get("clips") or []:
        traj_path = run / item["trajectory"]
        if not traj_path.is_file():
            raise FileNotFoundError(f"Archived trajectory missing: {traj_path}")
        if item.get("trajectory_sha256"):
            actual = hashlib.sha256(traj_path.read_bytes()).hexdigest()
            if actual != item["trajectory_sha256"]:
                raise ValueError(f"Archived trajectory checksum mismatch: {traj_path}")
        traj = load_robot_trajectory(traj_path)
        require_joint_order(traj, robot_cfg.xml_order)
        vis_rel = item.get("vision_motion")
        vis_path = (run / vis_rel) if vis_rel else None
        entries.append(
            MotionDatasetEntry(
                name=str(item["clip"]),
                source=str(item.get("source", "archive")),
                split=str(item["split"]),
                trajectory_path=traj_path,
                trajectory=traj,
                vision_motion_path=vis_path if (vis_path and vis_path.is_file()) else None,
            )
        )
    return entries


def load_archived_rl_configs(
    run_dir: str | Path,
    default_robot_cfg_path: str | Path,
    default_control_cfg_path: str | Path,
) -> Tuple[Path, Path, RobotConfig, ControlConfig]:
    """Load frozen config/ snapshots from run_dir and overlay recorded physics params from input.json."""
    run = Path(run_dir)
    archived_robot = run / "config" / "robot.yaml"
    archived_control = run / "config" / "control.yaml"
    robot_path = archived_robot if archived_robot.is_file() else Path(default_robot_cfg_path)
    control_path = archived_control if archived_control.is_file() else Path(default_control_cfg_path)
    robot_cfg = load_robot_config(robot_path)
    ctrl_cfg = load_control_config(control_path, robot_path)

    meta_path = run / "input.json"
    pmeta_path = run / "policy_meta.json"
    ds_manifest_path = run / "dataset" / "manifest.json"
    inp = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    pmeta = json.loads(pmeta_path.read_text(encoding="utf-8")) if pmeta_path.is_file() else {}
    ds_manifest = (
        json.loads(ds_manifest_path.read_text(encoding="utf-8"))
        if ds_manifest_path.is_file()
        else {}
    )

    model_snap = inp.get("model_snapshot") or ds_manifest.get("model_snapshot")
    if isinstance(model_snap, dict) and model_snap.get("mjcf_xml"):
        archived_mjcf = (run / str(model_snap["mjcf_xml"])).resolve()
        if not archived_mjcf.is_file():
            raise FileNotFoundError(f"Archived robot MJCF model missing: {archived_mjcf}")
        expected_sha = model_snap.get("mjcf_sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(archived_mjcf.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(f"Archived robot MJCF checksum mismatch: {archived_mjcf}")
        robot_cfg = replace(robot_cfg, mjcf_xml=archived_mjcf)
        ctrl_cfg.mjcf_xml = archived_mjcf
    elif isinstance(model_snap, dict) and model_snap.get("source_mjcf_sha256"):
        if ctrl_cfg.mjcf_xml.is_file():
            actual_sha = hashlib.sha256(ctrl_cfg.mjcf_xml.read_bytes()).hexdigest()
            if actual_sha != model_snap["source_mjcf_sha256"]:
                raise ValueError(
                    f"External robot MJCF changed since training: {ctrl_cfg.mjcf_xml}"
                )

    n_dof = len(ctrl_cfg.kp_xml)
    kp_src = inp.get("kp_xml") or pmeta.get("kp_xml")
    kd_src = inp.get("kd_xml") or pmeta.get("kd_xml")
    tq_src = inp.get("torque_limits_xml") or pmeta.get("torque_limits_xml")
    if kp_src is not None and len(kp_src) == n_dof:
        ctrl_cfg.kp_xml = np.asarray(kp_src, dtype=np.float64)
    if kd_src is not None and len(kd_src) == n_dof:
        ctrl_cfg.kd_xml = np.asarray(kd_src, dtype=np.float64)
    if tq_src is not None and len(tq_src) == n_dof:
        ctrl_cfg.torque_limits_xml = np.asarray(tq_src, dtype=np.float64)
    if inp.get("sim_dt") is not None:
        ctrl_cfg.sim_dt = float(inp["sim_dt"])
    elif pmeta.get("sim_dt") is not None:
        ctrl_cfg.sim_dt = float(pmeta["sim_dt"])
    if inp.get("fall_min_base_height_m") is not None:
        ctrl_cfg.fall_min_base_height_m = float(inp["fall_min_base_height_m"])
    if inp.get("fall_max_roll_pitch_rad") is not None:
        ctrl_cfg.fall_max_roll_pitch_rad = float(inp["fall_max_roll_pitch_rad"])

    rl_updates: Dict[str, object] = {}
    if inp.get("solver_iters") is not None:
        rl_updates["solver_iters"] = int(inp["solver_iters"])
    if inp.get("solver_ls_iters") is not None:
        rl_updates["solver_ls_iters"] = int(inp["solver_ls_iters"])
    if inp.get("control_freq_hz") is not None:
        rl_updates["control_freq_hz"] = float(inp["control_freq_hz"])
    elif pmeta.get("control_freq_hz") is not None:
        rl_updates["control_freq_hz"] = float(pmeta["control_freq_hz"])
    if isinstance(inp.get("reward_terms"), dict) and inp["reward_terms"]:
        rl_updates["reward_terms"] = {
            str(k): {str(pk): float(pv) for pk, pv in (v or {}).items()}
            for k, v in inp["reward_terms"].items()
        }
    if rl_updates:
        ctrl_cfg.rl_tracker = replace(ctrl_cfg.rl_tracker, **rl_updates)

    return robot_path, control_path, robot_cfg, ctrl_cfg


def build_training_mjcf_spec(ctrl_cfg: ControlConfig, robot_cfg: RobotConfig) -> mj.MjSpec:
    """Build a headless MuJoCo-Warp-stable MjSpec preserving inertias and sole footprint."""
    import mujoco as mj

    xml = ET.parse(ctrl_cfg.mjcf_xml).getroot()
    for child in list(xml):
        if child.tag not in {"compiler", "default", "worldbody"}:
            xml.remove(child)
    compiler = xml.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    for geom in xml.iter("geom"):
        geom.attrib.pop("material", None)
    world = xml.find("worldbody")
    if world is None:
        raise ValueError(f"MJCF missing <worldbody>: {ctrl_cfg.mjcf_xml}")
    for item in list(world):
        if item.tag != "body":
            world.remove(item)

    feet = robot_cfg.pose_landmarks
    foot_names = (*feet.ankles, *feet.toes) if feet is not None else ()
    ankle_names = feet.ankles if feet is not None else ()
    forearm_names = feet.forearms if feet is not None else ()
    capsules = ctrl_cfg.rl_tracker.foot_capsules
    forearm_to_hand = (
        {
            feet.forearms[0]: "hand_l_link",
            feet.forearms[1]: "hand_r_link",
        }
        if feet is not None and len(feet.forearms) == 2 and len(feet.wrist_offset_local_m) == 3
        else {}
    )
    hand_pos_str = (
        " ".join(f"{float(v):.6f}" for v in feet.wrist_offset_local_m)
        if forearm_to_hand
        else ""
    )
    for body in world.iter("body"):
        bname = body.get("name")
        foot_geom_idx = 0
        for geom in list(body.findall("geom")):
            if geom.get("type") == "mesh":
                body.remove(geom)
            elif capsules and bname in foot_names:
                body.remove(geom)
            else:
                if geom.get("type") == "cylinder":
                    geom.set("type", "capsule")
                if (
                    bname in forearm_names
                    and geom.get("type") == "sphere"
                    and geom.get("size") == "0.005"
                ):
                    body.remove(geom)
                    continue
                if bname in foot_names:
                    geom.set("name", f"foot_{bname}_{foot_geom_idx}")
                    foot_geom_idx += 1
                    geom.set("contype", "0")
                    geom.set("conaffinity", "1")
                    geom.set("condim", "3")
                    geom.set("priority", "1")
                    geom.set("friction", "0.6")
                else:
                    geom.set("contype", "0")
                    geom.set("conaffinity", "1")
                    geom.set("condim", "1")
                    geom.set("priority", "0")
        if capsules and bname in ankle_names:
            for i, (fromto, radius) in enumerate(capsules):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"foot_{bname}_{i}",
                    type="capsule",
                    fromto=fromto,
                    size=str(radius),
                    contype="0",
                    conaffinity="1",
                    condim="3",
                    priority="1",
                    friction="0.6",
                )
        if bname in forearm_to_hand and body.find(f"body[@name='{forearm_to_hand[bname]}']") is None:
            # Fixed massless virtual hand body at wrist offset so body_pos rewards observe elbow/arm-yaw.
            hand = ET.SubElement(body, "body", name=forearm_to_hand[bname], pos=hand_pos_str)
            ET.SubElement(
                hand,
                "inertial",
                pos="0 0 0",
                mass="1e-4",
                diaginertia="1e-7 1e-7 1e-7",
            )

    base = world.find("body")
    if base is None:
        raise ValueError(f"MJCF missing root body: {ctrl_cfg.mjcf_xml}")
    ET.SubElement(base, "site", name="base_imu", size="0.001")
    sensor = ET.SubElement(xml, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="base_imu")
    ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="base_imu")
    return mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))


def check_explicit_pd_stability(
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    *,
    hard_limit_ratio: float = 1.0,
) -> Dict[str, float]:
    """Check 500 Hz explicit-Euler damping stability ratio (kd * sim_dt / M_jj) per joint.

    GPU mjlab uses implicit damping while CPU rollout applies explicit PD torques; ratios
    above 1.0 trigger 250 Hz Nyquist oscillation on low-inertia joints (e.g. ankles).
    """
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv), dtype=np.float64)
    mj.mj_fullM(model, data, mass)
    ratios: Dict[str, float] = {}
    unstable: List[str] = []
    for i, name in enumerate(robot_cfg.xml_order):
        m_jj = float(mass[6 + i, 6 + i])
        ratio = float(ctrl_cfg.kd_xml[i] * ctrl_cfg.sim_dt / max(m_jj, 1e-8))
        ratios[name] = ratio
        if ratio > hard_limit_ratio:
            unstable.append(f"{name} (ratio={ratio:.2f}, kd={ctrl_cfg.kd_xml[i]:.2f}, M={m_jj:.4f})")
    if unstable:
        raise ValueError(
            "Explicit PD damping exceeds stability limit kd*sim_dt/M_jj <= "
            f"{hard_limit_ratio:.2f} (causes GPU->CPU 250 Hz oscillation): "
            + ", ".join(unstable)
        )
    return ratios


def compute_rl_action_scale(ctrl_cfg: ControlConfig, robot_cfg: RobotConfig) -> Dict[str, float]:
    """Compute per-joint XML-order action scales clamped to configured bounds."""
    rl = ctrl_cfg.rl_tracker
    return {
        name: float(
            np.clip(
                rl.action_scale_mult * ctrl_cfg.torque_limits_xml[i] / ctrl_cfg.kp_xml[i],
                rl.action_scale_min,
                rl.action_scale_max,
            )
        )
        for i, name in enumerate(robot_cfg.xml_order)
    }


def export_trajectories_for_supermimic(
    trajectories: Sequence[Tuple[str, RobotTrajectoryData]],
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    out_dir: str | Path,
) -> List[str]:
    """Export RobotTrajectoryData clips into SuperMimic/mjlab NPZ format (wxyz, XML order, world omega)."""
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: List[str] = []
    for name, traj in trajectories:
        require_joint_order(traj, robot_cfg.xml_order)
        if len(traj.root_pos) < 1:
            raise ValueError(f"Cannot export empty trajectory '{name}'")
        rot_wxyz = (
            np.asarray(traj.root_rot, dtype=np.float64)
            if traj.quat_order == "wxyz"
            else quat_xyzw_to_wxyz(traj.root_rot)
        )
        norms = np.linalg.norm(rot_wxyz, axis=-1, keepdims=True)
        rot_wxyz = np.where(norms > 1e-12, rot_wxyz / np.maximum(norms, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
        q = np.column_stack((traj.root_pos, rot_wxyz, traj.dof_pos))
        v = np.zeros((len(q), model.nv), dtype=np.float64)
        dt = 1.0 / float(traj.fps)
        for i in range(len(q) - 1):
            mj.mj_differentiatePos(model, v[i], dt, q[i], q[i + 1])
        if len(q) >= 2:
            v[-1] = v[-2]
        if traj.dof_vel is not None:
            v[:, 6:] = traj.dof_vel
        # mj_differentiatePos yields local free-joint angular velocity; mjlab expects world frame.
        omega_w = Rotation.from_quat(quat_wxyz_to_xyzw(q[:, 3:7])).apply(v[:, 3:6])
        path = out / f"{name}.npz"
        np.savez(
            path,
            root_pos_w=q[:, :3],
            root_quat_w=q[:, 3:7],
            root_lin_vel_w=v[:, :3],
            root_ang_vel_w=omega_w,
            joint_pos=q[:, 7:],
            joint_vel=v[:, 6:],
            joint_names=robot_cfg.xml_order,
            fps=float(traj.fps),
        )
        files.append(str(path.resolve()))
    return files


def configure_supermimic_env(
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    motion_files: Sequence[str],
    *,
    action_scale: Dict[str, float] | None = None,
):
    """Build an mjlab ManagerBasedRlEnvCfg configured for the target robot."""
    import mujoco as mj
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from supermimic.tasks.env_cfgs import gencoord_env_cfg

    rl = ctrl_cfg.rl_tracker
    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    substeps = round(1.0 / (rl.control_freq_hz * ctrl_cfg.sim_dt))
    if not np.isclose(substeps * ctrl_cfg.sim_dt * rl.control_freq_hz, 1.0):
        raise ValueError("control_freq_hz and sim_dt must yield an integer decimation")

    cfg = gencoord_env_cfg()
    names = robot_cfg.xml_order
    missing_defaults = [n for n in names if n not in robot_cfg.default_standing_dof_pos]
    if missing_defaults:
        raise ValueError(
            f"robot_cfg.default_standing_dof_pos missing joints: {missing_defaults}"
        )
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=float(ctrl_cfg.kp_xml[i]),
            damping=float(ctrl_cfg.kd_xml[i]),
            effort_limit=float(ctrl_cfg.torque_limits_xml[i]),
        )
        for i, name in enumerate(names)
    )
    cfg.scene.entities["robot"] = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(float(x) for x in model.qpos0[:3]),
            joint_pos=robot_cfg.default_standing_dof_pos,
            joint_vel={".*": 0.0},
        ),
        spec_fn=lambda: build_training_mjcf_spec(ctrl_cfg, robot_cfg),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators, soft_joint_pos_limit_factor=0.9
        ),
    )
    cfg.scene.sensors = ()
    cfg.sim.mujoco.timestep = float(ctrl_cfg.sim_dt)
    cfg.decimation = int(substeps)
    cfg.sim.mujoco.iterations = int(rl.solver_iters)
    cfg.sim.mujoco.ls_iterations = int(rl.solver_ls_iters)
    cfg.sim.nconmax = int(rl.nconmax)
    cfg.sim.njmax = int(rl.njmax)
    cfg.actions["joint_pos"].scale = (
        action_scale if action_scale is not None else compute_rl_action_scale(ctrl_cfg, robot_cfg)
    )
    cmd = cfg.commands["motion"]
    cmd.anchor_body_name = rl.anchor_body_name
    if not rl.tracked_body_names:
        raise ValueError("control.rl_tracker.tracked_body_names must be configured")
    cmd.body_names = tuple(rl.tracked_body_names)
    cmd.motion_file = list(motion_files)
    cmd.sampling_mode = "external"
    cfg.viewer.body_name = cmd.anchor_body_name
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"foot_.*"
    cfg.events["base_com"].params["asset_cfg"].body_names = (cmd.anchor_body_name,)
    for term_name, params in rl.reward_terms.items():
        if term_name not in cfg.rewards:
            raise ValueError(
                f"Unknown reward term '{term_name}' in control.rl_tracker.reward_terms; "
                f"available: {sorted(cfg.rewards)}"
            )
        unknown_params = set(params) - {"weight", "std"}
        if unknown_params:
            raise ValueError(
                f"Unsupported parameter(s) {sorted(unknown_params)} for reward term '{term_name}'"
            )
        if "weight" in params:
            cfg.rewards[term_name].weight = float(params["weight"])
        if "std" in params:
            if "std" not in cfg.rewards[term_name].params:
                raise ValueError(
                    f"Reward term '{term_name}' does not accept a 'std' parameter"
                )
            cfg.rewards[term_name].params["std"] = float(params["std"])
    return cfg


def export_universal_onnx(
    actor,
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    action_scale: Dict[str, float],
    actor_obs: str,
    history_length: int,
    out_dir: str | Path,
) -> Tuple[Path, Path]:
    """Export a motion-agnostic ONNX policy (history + actor_goal -> action) and metadata JSON."""
    import torch
    import torch.nn as nn
    from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES

    class _UniversalMotionPolicy(nn.Module):
        def __init__(self, src_actor):
            super().__init__()
            self.obs_normalizer = copy.deepcopy(src_actor.obs_normalizer).cpu().eval()
            self.goal_normalizer = (
                copy.deepcopy(src_actor.goal_normalizers["motion"]).cpu().eval()
            )
            self.encoder = copy.deepcopy(src_actor.encoders["motion"]).cpu().eval()
            self.decoder = copy.deepcopy(src_actor.decoder).cpu().eval()
            self.history_length = int(src_actor.history_length)
            self.obs_dim = int(src_actor.obs_dim)
            self.hist_size = self.history_length * self.obs_dim

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            history = obs[:, : self.hist_size].reshape(
                -1, self.history_length, self.obs_dim
            )
            goal = obs[:, self.hist_size :]
            history_n = self.obs_normalizer(history).reshape(-1, self.hist_size)
            z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
            return self.decoder(torch.cat([z, history_n], dim=-1))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = _UniversalMotionPolicy(actor).eval()
    goal_dim = next(ts for ts in actor.task_specs if ts.name == "motion").goal_dim
    input_dim = wrapper.hist_size + goal_dim
    onnx_path = out / "policy.onnx"
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, input_dim, dtype=torch.float32),),
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={},
        dynamo=False,
    )
    names = list(robot_cfg.xml_order)
    meta = {
        "schema_version": 1,
        "format": "supermimic_gencoord_universal",
        "robot": ctrl_cfg.robot,
        "joint_names": names,
        "default_joint_pos": [float(robot_cfg.default_standing_dof_pos[k]) for k in names],
        "action_scale": [float(action_scale[k]) for k in names],
        "kp_xml": [float(x) for x in ctrl_cfg.kp_xml],
        "kd_xml": [float(x) for x in ctrl_cfg.kd_xml],
        "torque_limits_xml": [float(x) for x in ctrl_cfg.torque_limits_xml],
        "control_freq_hz": float(ctrl_cfg.rl_tracker.control_freq_hz),
        "sim_dt": float(ctrl_cfg.sim_dt),
        "actor_obs": str(actor_obs),
        "history_length": int(history_length),
        "obs_dim": int(wrapper.obs_dim),
        "goal_dim": int(goal_dim),
        "num_goal_frames": int(NUM_GOAL_FRAMES),
        "goal_frame_stride": int(GOAL_FRAME_STRIDE),
        "action_dim": len(names),
        "onnx_file": onnx_path.name,
    }
    meta_path = out / "policy_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return onnx_path, meta_path


def install_rl_checkpoint(
    onnx_src: str | Path,
    meta_src: str | Path,
    target_onnx: str | Path,
) -> Tuple[Path, Path]:
    """Install exported ONNX policy and sibling metadata JSON to the formal checkpoint path."""
    dst_onnx = Path(target_onnx)
    dst_meta = dst_onnx.with_name(f"{dst_onnx.stem}_meta.json")
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx_src, dst_onnx)
    shutil.copyfile(meta_src, dst_meta)
    return dst_onnx, dst_meta


def train_supermimic_policy(
    entries: Sequence[MotionDatasetEntry],
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    out_dir: str | Path,
    train_cfg: SuperMimicTrainConfig | None = None,
    *,
    batch_path: str | Path | None = None,
    fingerprint: str | None = None,
    install_target: str | Path | None = None,
    robot_cfg_path: str | Path | None = None,
    control_cfg_path: str | Path | None = None,
) -> Dict[str, object]:
    """Train a SuperMimic GenCoord policy on GPU, validate finite weights, and export ONNX."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_BASE_URL"] = "http://127.0.0.1:1"
    import torch
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
    from supermimic.scripts.train_utils import create_env, setup_device

    tcfg = train_cfg or SuperMimicTrainConfig()
    rl = ctrl_cfg.rl_tracker
    iterations = int(tcfg.iterations if tcfg.iterations is not None else rl.iterations)
    if iterations < 11:
        raise ValueError("iterations must be at least 11 for replay warmup and update")
    explicit_pd_ratios = check_explicit_pd_stability(ctrl_cfg, robot_cfg)
    actor_obs = tcfg.actor_obs or rl.actor_obs
    history_length = (
        tcfg.history_length
        if tcfg.history_length is not None
        else (rl.history_length if actor_obs == "proprio" else 1)
    )
    if history_length > 1 and actor_obs != "proprio":
        raise ValueError("history_length > 1 requires actor_obs='proprio'")
    model_size = tcfg.model_size or rl.model_size
    if model_size not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_size '{model_size}'; choose from {sorted(MODEL_PRESETS)}")
    num_envs = int(tcfg.num_envs if tcfg.num_envs is not None else rl.num_envs)
    horizon = int(tcfg.horizon if tcfg.horizon is not None else rl.horizon)
    if num_envs < 2:
        raise ValueError(f"num_envs must be >= 2, got {num_envs}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    train_clips = [(e.name, e.trajectory) for e in entries if e.split == "train"]
    if not train_clips:
        raise ValueError("No training clips provided")

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive_info = archive_rl_dataset_snapshot(
        entries,
        out,
        mjcf_xml=ctrl_cfg.mjcf_xml,
        robot_cfg_path=robot_cfg_path,
        control_cfg_path=control_cfg_path,
    )
    motion_files = export_trajectories_for_supermimic(
        train_clips, ctrl_cfg, robot_cfg, out / "motions"
    )
    action_scale = compute_rl_action_scale(ctrl_cfg, robot_cfg)
    env_cfg = configure_supermimic_env(
        ctrl_cfg, robot_cfg, motion_files, action_scale=action_scale
    )
    env_cfg.seed = int(tcfg.seed)

    preset = MODEL_PRESETS[model_size]
    runner_cfg = SuperMimicRunnerCfg(
        max_iterations=iterations,
        save_interval=iterations - 1,
        log_interval=int(tcfg.log_interval),
        actor_obs=actor_obs,
        history_length=int(history_length),
        dynamics_hidden_dims=preset["dynamics_hidden_dims"],
        actor_hidden_dims=preset["actor_hidden_dims"],
        critic_hidden_dims=preset["critic_hidden_dims"],
    )
    runner_cfg.wm.batch_size = num_envs // 2
    runner_cfg.policy.batch_size = num_envs
    runner_cfg.policy.horizon = int(horizon)

    device = setup_device(tcfg.device)
    sim = create_env(env_cfg, num_envs, device)
    try:
        if sim.num_actions != len(robot_cfg.xml_order) or not np.isclose(
            sim.unwrapped.step_dt, 1.0 / rl.control_freq_hz
        ):
            raise ValueError("Action dimension or control frequency mismatch")

        manifest = {
            "robot": ctrl_cfg.robot,
            "batch": str(batch_path) if batch_path is not None else None,
            "fingerprint": fingerprint,
            **archive_info,
            "split": {e.name: e.split for e in entries},
            "train_clips_s": {
                e.name: round((len(e.trajectory.root_pos) - 1) / float(e.trajectory.fps), 2)
                for e in entries
                if e.split == "train"
            },
            "runner_cfg": asdict(runner_cfg),
            "action_scale": action_scale,
            "kp_xml": [float(x) for x in ctrl_cfg.kp_xml],
            "kd_xml": [float(x) for x in ctrl_cfg.kd_xml],
            "torque_limits_xml": [float(x) for x in ctrl_cfg.torque_limits_xml],
            "control_freq_hz": float(rl.control_freq_hz),
            "fall_min_base_height_m": float(ctrl_cfg.fall_min_base_height_m),
            "fall_max_roll_pitch_rad": float(ctrl_cfg.fall_max_roll_pitch_rad),
            "explicit_pd_ratios": {k: round(v, 4) for k, v in explicit_pd_ratios.items()},
            "reward_terms": {k: dict(v) for k, v in rl.reward_terms.items()},
            "solver_iters": int(rl.solver_iters),
            "solver_ls_iters": int(rl.solver_ls_iters),
            "num_envs": int(num_envs),
            "seed": int(tcfg.seed),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "sim_dt": float(ctrl_cfg.sim_dt),
            "decimation": int(env_cfg.decimation),
        }
        (out / "input.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        prev_cwd = Path.cwd()
        os.chdir(out)
        try:
            runner = SuperMimicRunner(
                env=sim,
                cfg=runner_cfg,
                task_id=f"SuperMimic-GenCoord-{ctrl_cfg.robot}",
                registry_name=None,
                device=device,
            )
            runner.run()
        finally:
            os.chdir(prev_cwd)
    finally:
        sim.close()

    def _finite(obj) -> bool:
        if isinstance(obj, dict):
            return all(_finite(v) for v in obj.values())
        return not torch.is_tensor(obj) or bool(torch.isfinite(obj).all())

    for name in ("actor", "world_model", "critic"):
        (ckpt,) = out.glob(f"logs/*/*/{name}.pt")
        if not _finite(torch.load(ckpt, map_location="cpu", weights_only=True)):
            raise FloatingPointError(f"Non-finite weights in {name} checkpoint: {ckpt}")

    onnx_path, meta_path = export_universal_onnx(
        runner.policy_learner.actor,
        ctrl_cfg,
        robot_cfg,
        action_scale,
        actor_obs,
        history_length,
        out,
    )
    installed = None
    if install_target is not None:
        dst_onnx, dst_meta = install_rl_checkpoint(onnx_path, meta_path, install_target)
        installed = {"onnx": str(dst_onnx), "meta": str(dst_meta)}

    summary: Dict[str, object] = {
        "iterations": iterations,
        "transitions": iterations * int(num_envs),
        "peak_torch_bytes": int(torch.cuda.max_memory_allocated())
        if torch.cuda.is_available()
        else 0,
        "policy_onnx": str(onnx_path),
        "policy_meta": str(meta_path),
        "installed_checkpoint": installed,
    }
    (out / "completed.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_supermimic_policy_gpu(
    run_dir: str | Path,
    entries: Sequence[MotionDatasetEntry],
    ctrl_cfg: ControlConfig,
    robot_cfg: RobotConfig,
    *,
    window_s: float = 3.0,
    windows_per_clip: int = 5,
    device: str = "cuda:0",
) -> Dict[str, object]:
    """Evaluate a trained SuperMimic actor on held-out test clips in GPU mjlab."""
    import torch
    from supermimic.representations import extract_actor_goal
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.train_utils import create_env, setup_device
    from supermimic.tasks.task_spec import build_actor_obs_td

    run = Path(run_dir).resolve()
    if not (run / "completed.json").is_file():
        raise FileNotFoundError(f"Incomplete SuperMimic training directory: {run}")
    meta = json.loads((run / "input.json").read_text(encoding="utf-8"))
    test_clips = [(e.name, e.trajectory) for e in entries if e.split == "test"]
    if not test_clips:
        raise ValueError("No held-out test clips available for evaluation")

    files = export_trajectories_for_supermimic(test_clips, ctrl_cfg, robot_cfg, run / "test")
    env_cfg = configure_supermimic_env(
        ctrl_cfg, robot_cfg, files, action_scale=meta.get("action_scale")
    )
    env_cfg.seed = int(meta.get("seed", 42))
    dev = setup_device(device)
    sim = create_env(env_cfg, len(files) * windows_per_clip, dev)
    try:
        runner_cfg = load_runner_cfg(meta)
        wm = build_world_model(runner_cfg, sim, dev)
        actor = build_actor(runner_cfg, wm, dev)
        actor.set_slot_mix({"motion": 1.0})
        (checkpoint,) = run.glob("logs/*/*/actor.pt")
        actor.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
        actor.eval()

        sim.reset()
        cmd = sim.unwrapped.command_manager.get_term("motion")
        hz = float(ctrl_cfg.rl_tracker.control_freq_hz)
        steps = round(window_s * hz)
        rows = []
        first = 0
        for name, end in zip(
            cmd.motion.motion_names, cmd.motion.motion_ends.tolist(), strict=True
        ):
            if end - first <= steps:
                raise ValueError(f"{name} shorter than evaluation window ({window_s}s)")
            for frame in np.linspace(first, end - 1 - steps, windows_per_clip, dtype=int):
                cmd.reset_to_frame(torch.tensor([len(rows)], device=dev), int(frame))
                rows.append({"clip": name, "start": int(frame - first)})
            first = end
        sim.unwrapped.sim.forward()
        cmd.update_relative_body_poses()

        obs = sim.get_observations()
        rep = wm.representation
        history_length = int(runner_cfg.history_length)
        sensor = rep.compute_actor_sensor(rep.represent(obs["full_state"]), obs["actor"])
        history = sensor[:, None].repeat(1, history_length, 1)

        alive = torch.ones(sim.num_envs, device=dev, dtype=torch.bool)
        survived = torch.zeros_like(alive, dtype=torch.long)
        joint_sq_sum = torch.zeros(sim.num_envs, device=dev)
        anchor_pos_sum = torch.zeros(sim.num_envs, device=dev)
        robot = sim.unwrapped.scene["robot"]

        with torch.inference_mode():
            for _ in range(steps):
                inputs = build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history)
                action = actor(inputs)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Invalid policy action during GPU evaluation")
                obs, _, _, _ = sim.step(action)
                alive &= ~sim.unwrapped.reset_terminated
                survived += alive
                q_err = (robot.data.joint_pos - cmd.joint_pos).pow(2).mean(dim=-1)
                pos_err = (cmd.robot_anchor_pos_w - cmd.anchor_pos_w).norm(dim=-1)
                joint_sq_sum += torch.where(alive, q_err, torch.zeros_like(q_err))
                anchor_pos_sum += torch.where(alive, pos_err, torch.zeros_like(pos_err))
                next_sensor = rep.compute_actor_sensor(
                    rep.represent(obs["full_state"]), obs["actor"]
                )
                if history_length > 1:
                    history = torch.cat([history[:, 1:], next_sensor[:, None]], dim=1)
                else:
                    history = next_sensor[:, None]
    finally:
        sim.close()

    joint_rmse = torch.sqrt(joint_sq_sum / survived.clamp(min=1))
    anchor_pos_mean = anchor_pos_sum / survived.clamp(min=1)
    for row, count, jrmse, aperr in zip(
        rows, survived.tolist(), joint_rmse.tolist(), anchor_pos_mean.tolist(), strict=True
    ):
        row.update(
            survived_s=count / hz,
            completed=count == steps,
            joint_rmse_rad=float(jrmse) if count > 0 else None,
            anchor_pos_err_m=float(aperr) if count > 0 else None,
        )
    valid_mask = survived > 0
    result: Dict[str, object] = {
        "actor_obs": runner_cfg.actor_obs,
        "history_length": history_length,
        "mean_s": float(survived.float().mean().item() / hz),
        "success": int(alive.sum().item()),
        "total_windows": len(rows),
        "mean_joint_rmse_rad": float(joint_rmse[valid_mask].mean().item())
        if bool(valid_mask.any())
        else None,
        "mean_anchor_pos_err_m": float(anchor_pos_mean[valid_mask].mean().item())
        if bool(valid_mask.any())
        else None,
        "windows": rows,
    }
    (run / "test.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
