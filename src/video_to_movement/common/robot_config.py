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
    )
