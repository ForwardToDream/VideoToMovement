"""Configuration dataclasses and YAML loaders for Roban S17 retargeting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


@dataclass(frozen=True)
class JointSpec:
    """Single actuated joint specification parsed from robot_*.yaml."""

    xml_index: int
    name: str
    group: str
    axis: Tuple[float, float, float]
    pos_limit_rad: Tuple[float, float]
    torque_limit_nm: float
    vel_limit_rad_s: float
    acc_limit_rad_s2: float


@dataclass
class RobotSpec:
    """Robot hardware, morphology, and joint ordering specification."""

    name: str
    mjcf_xml: Path
    urdf: Path
    total_mass_kg: float
    num_actuated_dof: int
    joints: List[JointSpec]
    xml_order: List[str]
    actuator_order: List[str]
    xml_to_actuator_indices: List[int]
    default_standing_dof_pos: Dict[str, float] = field(default_factory=dict)

    @property
    def pos_limits_rad(self) -> Tuple[List[float], List[float]]:
        lo = [j.pos_limit_rad[0] for j in self.joints]
        hi = [j.pos_limit_rad[1] for j in self.joints]
        return lo, hi


@dataclass
class RetargetingConfig:
    """Settings for human-to-robot kinematic motion retargeting."""

    robot: str = "roban_s17"
    primary_backend: str = "leju_gmr"
    solver: str = "daqp"
    damping: float = 0.5
    max_iter: int = 12
    use_velocity_limit: bool = True
    max_joint_vel_rad_s: float = 9.424778
    ground_height_m: float = 0.0
    initial_knee_flexion_fraction: float = 0.1
    output_fps: float = 30.0
    posture_weight: float = 0.05


def load_robot_spec(path: str | Path) -> RobotSpec:
    """Load RobotSpec from config/robots/*/robot_*.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    r = raw["robot"]
    m = raw["morphology"]
    jo = raw["joint_orders"]

    joints = [
        JointSpec(
            xml_index=int(j["xml_index"]),
            name=str(j["name"]),
            group=str(j["group"]),
            axis=tuple(float(v) for v in j["axis"]),
            pos_limit_rad=(float(j["pos_limit_rad"][0]), float(j["pos_limit_rad"][1])),
            torque_limit_nm=float(j["torque_limit_nm"]),
            vel_limit_rad_s=float(j["vel_limit_rad_s"]),
            acc_limit_rad_s2=float(j["acc_limit_rad_s2"]),
        )
        for j in sorted(raw["joints"], key=lambda item: int(item["xml_index"]))
    ]

    return RobotSpec(
        name=str(r["name"]),
        mjcf_xml=Path(r["mjcf_xml"]),
        urdf=Path(r["urdf"]),
        total_mass_kg=float(m["total_mass_kg"]),
        num_actuated_dof=int(m["num_actuated_dof"]),
        joints=joints,
        xml_order=[str(x) for x in jo["xml_order"]],
        actuator_order=[str(x) for x in jo["actuator_order"]],
        xml_to_actuator_indices=[int(i) for i in jo["xml_to_actuator_indices"]],
        default_standing_dof_pos={
            str(k): float(v)
            for k, v in (raw.get("default_standing_dof_pos_xml", {}) or {}).items()
        },
    )


def load_retargeting_config(path: str | Path) -> RetargetingConfig:
    """Load RetargetingConfig from config/robots/*/retargeting_*.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rt = raw.get("retargeting", raw)
    gmr = rt.get("leju_gmr", {}) or {}
    out = gmr.get("output", {}) or {}
    return RetargetingConfig(
        robot=str(rt.get("robot", "roban_s17")),
        primary_backend=str(rt.get("primary_backend", "leju_gmr")),
        solver=str(gmr.get("solver", "daqp")),
        damping=float(gmr.get("damping", 0.5)),
        max_iter=int(gmr.get("max_iter", 12)),
        use_velocity_limit=bool(gmr.get("use_velocity_limit", True)),
        max_joint_vel_rad_s=float(gmr.get("max_joint_vel_rad_s", 9.424778)),
        ground_height_m=float(gmr.get("ground_height_m", 0.0)),
        initial_knee_flexion_fraction=float(
            gmr.get("initial_knee_flexion_fraction", 0.1)
        ),
        output_fps=float(out.get("fps", 50.0)),
        posture_weight=float(gmr.get("posture_weight", 0.05)),
    )
