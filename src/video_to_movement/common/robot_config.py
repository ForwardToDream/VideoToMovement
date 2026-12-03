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


def load_robot_config(path: str | Path) -> RobotConfig:
    """Load shared robot fields. Stage-specific loaders choose which fields they need."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    robot = raw.get("robot") or {}
    morphology = raw.get("morphology") or {}
    orders = raw.get("joint_orders") or {}

    joints = []
    for item in raw.get("joints", []):
        lo, hi = item["pos_limit_rad"]
        joint = JointConfig(
            xml_index=int(item["xml_index"]),
            name=str(item["name"]),
            pos_limit_rad=(float(lo), float(hi)),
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

    return RobotConfig(
        name=str(robot["name"]) if "name" in robot else None,
        mjcf_xml=Path(robot["mjcf_xml"]) if robot.get("mjcf_xml") else None,
        urdf=Path(robot["urdf"]) if robot.get("urdf") else None,
        total_mass_kg=float(morphology["total_mass_kg"]) if "total_mass_kg" in morphology else None,
        num_actuated_dof=int(morphology["num_actuated_dof"]) if "num_actuated_dof" in morphology else None,
        joints=joints,
        xml_order=xml_order,
        actuator_order=[str(name) for name in orders["actuator_order"]] if "actuator_order" in orders else None,
        xml_to_actuator_indices=(
            [int(index) for index in orders["xml_to_actuator_indices"]]
            if "xml_to_actuator_indices" in orders else None
        ),
        default_standing_dof_pos={
            str(name): float(angle)
            for name, angle in (raw.get("default_standing_dof_pos_xml") or {}).items()
        },
    )
