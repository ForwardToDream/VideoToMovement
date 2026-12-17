"""Shared robot model and XML-ordered joint configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import yaml


class JointConfig(TypedDict, total=False):
    xml_index: int
    name: str
    pos_limit_rad: tuple[float, float]
    torque_limit_nm: float
    group: str
    axis: tuple[float, ...]
    vel_limit_rad_s: float
    acc_limit_rad_s2: float


@dataclass(frozen=True)
class PoseLandmarks:
    """Body names and local wrist offset for comparing motion across morphologies."""

    torso: str
    head: str
    shoulders: tuple[str, str]
    forearms: tuple[str, str]
    ankles: tuple[str, str]
    toes: tuple[str, str]
    wrist_offset_local_m: tuple[float, ...]
    pelvis: str | None = None
    hips: tuple[str, str] | None = None
    knees: tuple[str, str] | None = None


@dataclass(frozen=True)
class KinodynamicGeometry:
    """Robot-specific morphological geometry loaded strictly from robot_*.yaml."""

    pelvis_body: str
    torso_body: str
    imu_site: str | None
    shoulder_bodies: tuple[str, str]
    elbow_bodies: tuple[str, str]
    foot_bodies: tuple[str, str]
    upper_arm_length_m: float
    forearm_length_m: float
    wrist_offset_local_m: tuple[float, float, float]
    sole_center_local_m: tuple[float, float, float]
    sole_corners_local_m: tuple[tuple[float, float, float], ...]
    sole_bottom_z_local_m: float
    nominal_leg_length_m: float
    nominal_pelvis_height_m: float
    neutral_ankle_rel_left_m: tuple[float, float, float]
    neutral_ankle_rel_right_m: tuple[float, float, float]
    passive_head_joints: tuple[str, ...] = ()
    self_collision_body_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RobotConfig:
    """Robot model paths, joint limits and mapping shared by multiple stages."""

    name: str | None
    mjcf_xml: Path | None
    urdf: Path | None
    total_mass_kg: float | None
    num_actuated_dof: int | None
    joints: list[JointConfig]
    xml_order: list[str] | None
    actuator_order: list[str] | None
    xml_to_actuator_indices: list[int] | None
    default_standing_dof_pos: dict[str, float]
    pose_landmarks: PoseLandmarks | None = None
    kinodynamic_geometry: KinodynamicGeometry | None = None


def _load_pose_landmarks(morphology: dict) -> PoseLandmarks | None:
    if "wrist_offset_local_m" not in morphology:
        return None
    offset = tuple(float(x) for x in morphology["wrist_offset_local_m"])
    if len(offset) != 3:
        raise ValueError("wrist_offset_local_m must contain three coordinates")
    return PoseLandmarks(
        torso=str(morphology.get("torso_body", morphology["base_body"])),
        head=str(morphology["head_links_fixed"][-1]),
        shoulders=_body_pair(morphology["shoulder_site_bodies"]),
        forearms=_body_pair(morphology["forearm_bodies"]),
        ankles=_body_pair(morphology["foot_bodies"]),
        toes=_body_pair(morphology["toe_bodies"]),
        wrist_offset_local_m=offset,
        pelvis=str(morphology.get("pelvis_body", morphology["base_body"])),
        hips=_body_pair(morphology["hip_bodies"]) if morphology.get("hip_bodies") else None,
        knees=_body_pair(morphology["knee_bodies"]) if morphology.get("knee_bodies") else None,
    )


def _vec3(raw: object, name: str) -> tuple[float, float, float]:
    vals = tuple(float(x) for x in raw)  # type: ignore[arg-type]
    if len(vals) != 3:
        raise ValueError(f"{name} must contain exactly 3 coordinates")
    return vals


def _load_kinodynamic_geometry(morphology: dict) -> KinodynamicGeometry | None:
    foot = morphology.get("foot_geometry")
    arm = morphology.get("arm_geometry")
    if not isinstance(foot, dict) or not isinstance(arm, dict):
        return None
    corners = tuple(_vec3(c, "foot_geometry.sole_corners_local_m") for c in foot["sole_corners_local_m"])
    if not corners:
        raise ValueError("foot_geometry.sole_corners_local_m must be non-empty")
    return KinodynamicGeometry(
        pelvis_body=str(morphology.get("pelvis_body", morphology["base_body"])),
        torso_body=str(morphology.get("torso_body", morphology["base_body"])),
        imu_site=str(morphology["imu_site"]) if morphology.get("imu_site") else None,
        shoulder_bodies=_body_pair(morphology["shoulder_site_bodies"]),
        elbow_bodies=_body_pair(morphology["forearm_bodies"]),
        foot_bodies=_body_pair(morphology["foot_bodies"]),
        upper_arm_length_m=float(arm["upper_arm_length_m"]),
        forearm_length_m=float(arm["forearm_length_m"]),
        wrist_offset_local_m=_vec3(morphology["wrist_offset_local_m"], "wrist_offset_local_m"),
        sole_center_local_m=_vec3(foot["sole_center_local_m"], "foot_geometry.sole_center_local_m"),
        sole_corners_local_m=corners,
        sole_bottom_z_local_m=float(foot.get("sole_bottom_z_local_m", -0.04)),
        nominal_leg_length_m=float(foot["nominal_leg_length_m"]),
        nominal_pelvis_height_m=float(foot["nominal_pelvis_height_m"]),
        neutral_ankle_rel_left_m=_vec3(foot["neutral_ankle_rel_left_m"], "foot_geometry.neutral_ankle_rel_left_m"),
        neutral_ankle_rel_right_m=_vec3(foot["neutral_ankle_rel_right_m"], "foot_geometry.neutral_ankle_rel_right_m"),
        passive_head_joints=tuple(str(j) for j in (morphology.get("passive_head_joints") or ())),
        self_collision_body_pairs=tuple(
            (str(pair[0]), str(pair[1]))
            for pair in (morphology.get("self_collision_body_pairs") or ())
            if len(pair) == 2
        ),
    )


def _body_pair(bodies: dict) -> tuple[str, str]:
    return str(bodies["left"]), str(bodies["right"])


def _resolve_asset_path(raw_value: object, cfg_path: Path) -> Path | None:
    if not raw_value:
        return None
    p = Path(str(raw_value))
    if p.is_absolute() or p.exists():
        return p
    rel = (cfg_path.parent / p).resolve()
    return rel if rel.exists() else p


def load_robot_config(path: str | Path) -> RobotConfig:
    """Load shared robot fields. Stage-specific loaders choose which fields they need."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    robot = raw.get("robot") or {}
    morphology = raw.get("morphology") or {}
    orders = raw.get("joint_orders") or {}

    joints = []
    for item in raw.get("joints", []):
        lo, hi = float(item["pos_limit_rad"][0]), float(item["pos_limit_rad"][1])
        if lo > hi:
            raise ValueError(f"Joint {item['name']} has pos_limit_rad lo > hi ({lo} > {hi}) in {path}")
        joint = JointConfig(
            xml_index=int(item["xml_index"]),
            name=str(item["name"]),
            pos_limit_rad=(lo, hi),
            torque_limit_nm=float(item["torque_limit_nm"]),
        )
        if "group" in item:
            joint["group"] = str(item["group"])
        if "axis" in item:
            joint["axis"] = tuple(float(value) for value in item["axis"])
        if "vel_limit_rad_s" in item:
            joint["vel_limit_rad_s"] = float(item["vel_limit_rad_s"])
        if "acc_limit_rad_s2" in item:
            joint["acc_limit_rad_s2"] = float(item["acc_limit_rad_s2"])
        joints.append(joint)
    joints.sort(key=lambda joint: joint["xml_index"])

    xml_order = [str(name) for name in orders["xml_order"]] if "xml_order" in orders else None
    joint_names = [joint["name"] for joint in joints]
    if len(set(joint_names)) != len(joints) or len({j["xml_index"] for j in joints}) != len(joints):
        raise ValueError(f"Robot joint names and XML indices must be unique in {path}")
    if xml_order is not None and joints and xml_order != joint_names:
        raise ValueError(f"joint_orders.xml_order does not match the XML-indexed joints in {path}")
    num_dof = int(morphology["num_actuated_dof"]) if "num_actuated_dof" in morphology else None
    if num_dof is not None and joints and num_dof != len(joints):
        raise ValueError(f"morphology.num_actuated_dof ({num_dof}) != len(joints) ({len(joints)}) in {path}")
    actuator_order = (
        [str(name) for name in orders["actuator_order"]] if "actuator_order" in orders else None
    )
    xml_to_act = (
        [int(index) for index in orders["xml_to_actuator_indices"]]
        if "xml_to_actuator_indices" in orders else None
    )
    if xml_to_act is not None and joints:
        if sorted(xml_to_act) != list(range(len(joints))):
            raise ValueError(f"joint_orders.xml_to_actuator_indices must be a permutation of 0..{len(joints)-1} in {path}")
        if actuator_order is not None and [joint_names[i] for i in xml_to_act] != actuator_order:
            raise ValueError(f"joint_orders.xml_to_actuator_indices does not map xml_order to actuator_order in {path}")

    return RobotConfig(
        name=str(robot["name"]) if "name" in robot else None,
        mjcf_xml=_resolve_asset_path(robot.get("mjcf_xml"), cfg_path),
        urdf=_resolve_asset_path(robot.get("urdf"), cfg_path),
        total_mass_kg=float(morphology["total_mass_kg"]) if "total_mass_kg" in morphology else None,
        num_actuated_dof=num_dof,
        joints=joints,
        xml_order=xml_order,
        actuator_order=actuator_order,
        xml_to_actuator_indices=xml_to_act,
        default_standing_dof_pos={
            str(name): float(angle)
            for name, angle in (raw.get("default_standing_dof_pos_xml") or {}).items()
        },
        pose_landmarks=_load_pose_landmarks(morphology),
        kinodynamic_geometry=_load_kinodynamic_geometry(morphology),
    )
