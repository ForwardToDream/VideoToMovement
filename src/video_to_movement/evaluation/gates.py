"""Single-source-of-truth execution quality gates and conjunctive batch audit."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _get_threshold(thresholds: Any, key: str, default: float | None = None) -> float | None:
    val = thresholds.get(key, default) if isinstance(thresholds, Mapping) else getattr(thresholds, key, default)
    return None if val is None else float(val)


def _extract_fid_mean(fid: Mapping[str, Any] | None, side: str | None, metric: str) -> float | None:
    if not isinstance(fid, Mapping):
        return None
    node = fid.get(side) if side is not None else fid
    if not isinstance(node, Mapping):
        return None
    entry = node.get(metric)
    if isinstance(entry, Mapping):
        val = entry.get("mean")
        return None if val is None else float(val)
    return None if entry is None else float(entry)


def evaluate_execution_quality_gates(
    *,
    rl_metrics: Mapping[str, Any],
    human_fidelity: Mapping[str, Any] | None,
    worst_self_collision_mm: float,
    fell: bool,
    thresholds: Any,
) -> dict[str, Any]:
    """Evaluate all physical execution, contact stability, and locomotion gates for one clip."""
    violations: list[str] = []
    details: list[dict[str, Any]] = []
    measured: dict[str, float | None] = {}

    def _check_max(name: str, val: float | None, limit_key: str, *, fmt: str = ".4g") -> None:
        measured[name] = None if val is None else float(val)
        lim = _get_threshold(thresholds, limit_key)
        if val is None or lim is None:
            return
        v = float(val)
        if v > lim:
            violations.append(name)
            details.append(
                {
                    "metric": name,
                    "value": v,
                    "limit": lim,
                    "op": "<=",
                    "message": f"{name}={v:{fmt}} > {lim:{fmt}}",
                }
            )

    def _check_min(name: str, val: float | None, limit_key: str, *, fmt: str = ".4g") -> None:
        measured[name] = None if val is None else float(val)
        lim = _get_threshold(thresholds, limit_key)
        if val is None or lim is None:
            return
        v = float(val)
        if v < lim:
            violations.append(name)
            details.append(
                {
                    "metric": name,
                    "value": v,
                    "limit": lim,
                    "op": ">=",
                    "message": f"{name}={v:{fmt}} < {lim:{fmt}}",
                }
            )

    if fell:
        details.append(
            {
                "metric": "fell",
                "value": 1.0,
                "limit": 0.0,
                "op": "==",
                "message": "fell=True (hard accident failure)",
            }
        )

    _check_max("dof_tracking_rmse_rad", rl_metrics.get("dof_tracking_rmse_rad"), "max_dof_tracking_rmse_rad")
    _check_max("upper_body_dof_rmse_rad", rl_metrics.get("upper_body_dof_rmse_rad"), "max_upper_body_rmse_rad")
    _check_max("rms_jerk_rad_s3", rl_metrics.get("rms_jerk_rad_s3"), "max_rms_jerk_rad_s3", fmt=".1f")
    _check_max("acc_power_above_6hz_ratio", rl_metrics.get("acc_power_above_6hz_ratio"), "max_acc_power_above_6hz_ratio")
    _check_max("mean_foot_slip_per_step_m", rl_metrics.get("mean_foot_slip_per_step_m"), "max_foot_slip_per_step_m")
    _check_max("touchdown_slip_p95_m", rl_metrics.get("touchdown_slip_p95_m"), "max_touchdown_slip_p95_m")
    _check_max("contact_chatter_per_min", rl_metrics.get("contact_chatter_per_min"), "max_contact_chatter_per_min", fmt=".1f")
    _check_max("torque_saturation_rate", rl_metrics.get("torque_saturation_rate"), "max_torque_saturation_rate")
    _check_max("worst_self_collision_mm", float(worst_self_collision_mm), "max_self_collision_mm", fmt=".2f")
    _check_max("joint_limit_violation_rate", rl_metrics.get("joint_limit_violation_rate"), "max_joint_limit_violation_rate")
    _check_max("vel_limit_violation_rate", rl_metrics.get("vel_limit_violation_rate"), "max_vel_limit_violation_rate")
    _check_max("acc_limit_violation_rate", rl_metrics.get("acc_limit_violation_rate"), "max_acc_limit_violation_rate")
    _check_max("root_pos_err_m", rl_metrics.get("root_pos_err_m"), "max_root_pos_err_m", fmt=".3f")
    _check_max("root_ori_err_deg", rl_metrics.get("root_ori_err_deg"), "max_root_ori_err_deg", fmt=".1f")

    forearm_l = _extract_fid_mean(human_fidelity, "left", "forearm_direction_error_deg")
    forearm_r = _extract_fid_mean(human_fidelity, "right", "forearm_direction_error_deg")
    forearm_max: float | None = None
    if forearm_l is not None and forearm_r is not None:
        forearm_max = max(forearm_l, forearm_r)
    elif forearm_l is not None:
        forearm_max = forearm_l
    elif forearm_r is not None:
        forearm_max = forearm_r
    _check_max("forearm_direction_error_deg", forearm_max, "max_forearm_direction_err_deg", fmt=".1f")

    torso_up = _extract_fid_mean(human_fidelity, None, "torso_up_error_deg")
    _check_max("torso_up_error_deg", torso_up, "max_torso_up_err_deg", fmt=".1f")

    human_xy_rmse = _extract_fid_mean(human_fidelity, None, "human_xy_rmse_m")
    _check_max("human_xy_rmse_m", human_xy_rmse, "max_human_xy_rmse_m", fmt=".3f")

    xy_ratio = _extract_fid_mean(human_fidelity, None, "root_xy_range_ratio")
    measured["root_xy_range_ratio"] = xy_ratio
    min_r = _get_threshold(thresholds, "min_root_xy_range_ratio")
    max_r = _get_threshold(thresholds, "max_root_xy_range_ratio")
    if xy_ratio is not None:
        if min_r is not None and xy_ratio < min_r:
            violations.append("root_xy_range_ratio")
            details.append(
                {
                    "metric": "root_xy_range_ratio",
                    "value": xy_ratio,
                    "limit": min_r,
                    "op": ">=",
                    "message": f"root_xy_range_ratio={xy_ratio:.2f} < {min_r:.2f}",
                }
            )
        elif max_r is not None and xy_ratio > max_r:
            violations.append("root_xy_range_ratio")
            details.append(
                {
                    "metric": "root_xy_range_ratio",
                    "value": xy_ratio,
                    "limit": max_r,
                    "op": "<=",
                    "message": f"root_xy_range_ratio={xy_ratio:.2f} > {max_r:.2f}",
                }
            )

    xy_corr = _extract_fid_mean(human_fidelity, None, "root_xy_vel_corr")
    _check_min("root_xy_vel_corr", xy_corr, "min_root_xy_vel_corr", fmt=".2f")

    status = "failed_fall" if fell else ("passed" if not violations else "degraded")
    return {
        "status": status,
        "passed": (not fell) and (len(violations) == 0),
        "violations": violations,
        "violation_details": details,
        "measured": measured,
    }


_LOWER_IS_WORSE_METRICS = {"root_xy_vel_corr"}


def audit_batch_quality(clip_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Conjunctive All-Clips x All-Metrics audit: ANY single clip/metric failure fails the batch.

    Each record must contain:
      - 'clip': str
      - 'status': str ('passed' | 'degraded' | 'failed_fall' | 'failed')
      - 'violation_details': list[dict] (optional; falls back to 'violations')
      - 'measured': dict[str, float | None] (optional)
    """
    total = len(clip_records)
    failed_clips: list[dict[str, Any]] = []
    worst_by_metric: dict[str, dict[str, Any]] = {}
    violation_counts: dict[str, int] = {}

    for rec in clip_records:
        clip = str(rec.get("clip", "unknown"))
        status = str(rec.get("status", "unknown"))
        v_details = list(rec.get("violation_details") or [])
        v_names = list(rec.get("violations") or [d.get("metric", "") for d in v_details])
        passed = bool(rec.get("passed", status == "passed" and not v_names))
        if not passed:
            msgs = [str(d.get("message", d.get("metric", ""))) for d in v_details] or [
                str(m) for m in v_names
            ] or [f"status={status}"]
            failed_clips.append(
                {
                    "clip": clip,
                    "status": status,
                    "violations": v_names,
                    "messages": msgs,
                }
            )
            for m_name in set(v_names) or {status}:
                violation_counts[m_name] = violation_counts.get(m_name, 0) + 1

        measured = rec.get("measured") or {}
        if isinstance(measured, Mapping):
            for metric, val in measured.items():
                if val is None:
                    continue
                fv = float(val)
                cur = worst_by_metric.get(metric)
                if metric == "root_xy_range_ratio":
                    is_worse = cur is None or abs(fv - 1.0) > abs(float(cur["value"]) - 1.0)
                elif metric in _LOWER_IS_WORSE_METRICS:
                    is_worse = cur is None or fv < float(cur["value"])
                else:
                    is_worse = cur is None or fv > float(cur["value"])
                if is_worse:
                    worst_by_metric[metric] = {"clip": clip, "value": fv}

    n_failed = len(failed_clips)
    n_passed = total - n_failed
    return {
        "overall_passed": (total > 0 and n_failed == 0),
        "passed_count": n_passed,
        "failed_count": n_failed,
        "total_count": total,
        "pass_rate": f"{n_passed}/{total}",
        "violation_counts_by_metric": dict(sorted(violation_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "worst_by_metric": worst_by_metric,
        "failed_clips": failed_clips,
    }


def format_batch_quality_audit(audit: Mapping[str, Any], *, title: str = "Quality Gate Audit") -> str:
    """Format a human-readable strict All-Clips x All-Metrics report highlighting every failure."""
    verdict = "PASS" if audit.get("overall_passed") else "FAIL"
    lines = [
        f"=== {title}: {verdict} ({audit.get('pass_rate', '0/0')} clips passed ALL gates) ==="
    ]
    v_counts = audit.get("violation_counts_by_metric") or {}
    if v_counts:
        summary = ", ".join(f"{k}:{v}" for k, v in v_counts.items())
        lines.append(f"  Violated gates across batch: {summary}")
    failed = audit.get("failed_clips") or []
    if failed:
        lines.append("  Failing clips (every violation listed):")
        for fc in failed:
            lines.append(f"    [FAIL] {fc['clip']:16s} ({fc['status']}): " + " | ".join(fc["messages"]))
    else:
        lines.append("  All clips passed every single quality gate.")
    return "\n".join(lines)
