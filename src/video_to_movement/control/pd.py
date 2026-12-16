"""Joint-space PD tracking controller with XML-to-actuator index mapping and safety clipping."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .config import ControlConfig


class JointPDController:
    """Computes actuator-ordered joint torques from XML-ordered state & reference targets."""

    def __init__(
        self,
        kp_xml: np.ndarray,
        kd_xml: np.ndarray,
        torque_limits_xml: np.ndarray,
        xml_to_actuator_indices: Sequence[int],
        pos_min_xml: np.ndarray | None = None,
        pos_max_xml: np.ndarray | None = None,
        soft_limit_margin_rad: float = 0.02,
        enable_torque_clip: bool = True,
        enable_joint_soft_limit: bool = True,
    ) -> None:
        self.kp_xml = np.asarray(kp_xml, dtype=np.float64)
        self.kd_xml = np.asarray(kd_xml, dtype=np.float64)
        self.torque_limits_xml = np.asarray(torque_limits_xml, dtype=np.float64)
        self._neg_torque_limits = -self.torque_limits_xml
        self.xml_to_act = np.asarray(list(xml_to_actuator_indices), dtype=np.int64)
        self.pos_min_xml = np.asarray(pos_min_xml, dtype=np.float64) if pos_min_xml is not None else None
        self.pos_max_xml = np.asarray(pos_max_xml, dtype=np.float64) if pos_max_xml is not None else None
        self.soft_limit_margin_rad = float(soft_limit_margin_rad)
        self.enable_torque_clip = bool(enable_torque_clip)
        self.enable_joint_soft_limit = bool(enable_joint_soft_limit)
        self._soft_lo = (
            self.pos_min_xml + self.soft_limit_margin_rad
            if (self.enable_joint_soft_limit and self.pos_min_xml is not None and self.pos_max_xml is not None)
            else None
        )
        self._soft_hi = (
            self.pos_max_xml - self.soft_limit_margin_rad
            if self._soft_lo is not None
            else None
        )
        self._tau_buf = np.empty_like(self.kp_xml)
        self._q_ref_buf = np.empty_like(self.kp_xml)

    @classmethod
    def from_config(cls, config: ControlConfig) -> JointPDController:
        """Create the configured controller, including the actuator map and safety limits."""
        return cls(
            kp_xml=config.kp_xml,
            kd_xml=config.kd_xml,
            torque_limits_xml=config.torque_limits_xml,
            xml_to_actuator_indices=config.xml_to_actuator_indices,
            pos_min_xml=config.pos_min_xml,
            pos_max_xml=config.pos_max_xml,
            soft_limit_margin_rad=config.soft_limit_margin_rad,
            enable_torque_clip=config.enable_torque_clip,
            enable_joint_soft_limit=config.enable_joint_soft_limit,
        )

    def compute_torques(
        self,
        q_xml: np.ndarray,
        qd_xml: np.ndarray,
        q_des_xml: np.ndarray,
        qd_des_xml: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ctrl_actuator_order, saturated_mask_xml)."""
        if self._soft_lo is not None and self._soft_hi is not None:
            q_ref = np.minimum(np.maximum(q_des_xml, self._soft_lo, out=self._q_ref_buf), self._soft_hi, out=self._q_ref_buf)
        else:
            q_ref = q_des_xml

        tau_xml = self._tau_buf
        if qd_des_xml is None:
            np.subtract(q_ref, q_xml, out=tau_xml)
            tau_xml *= self.kp_xml
            tau_xml -= self.kd_xml * qd_xml
        else:
            np.subtract(q_ref, q_xml, out=tau_xml)
            tau_xml *= self.kp_xml
            tau_xml += self.kd_xml * (qd_des_xml - qd_xml)

        saturated = (tau_xml > self.torque_limits_xml) | (tau_xml < self._neg_torque_limits)
        if self.enable_torque_clip:
            np.minimum(np.maximum(tau_xml, self._neg_torque_limits, out=tau_xml), self.torque_limits_xml, out=tau_xml)

        # Map XML joint order (waist at 0) -> MuJoCo <actuator> order (legs 0..11, waist 12, arms 13..20)
        return tau_xml[self.xml_to_act], saturated
