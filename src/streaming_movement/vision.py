"""Lightweight real-time 3D human pose frontend for causal streaming imitation.

Unified frame-by-frame contract:
    frontend.infer(bgr_frame, timestamp_s) -> VisionFrameResult

Outputs standardized Z-up SMPL-24 (24, 3) keypoints in meters together with continuous
per-joint frustum/visibility observability weights in [0, 1] for partial-body tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Literal

import cv2
import numpy as np

from .observability import assemble_smpl24_conf, frustum_observability

MediaPipeVariant = Literal["lite", "full", "heavy"]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_DEPS_FALLBACK = _REPO_ROOT / "runtime/streaming_lab/deps"
_DEFAULT_MODEL_DIRS = (
    _REPO_ROOT / "data/checkpoints/mediapipe",
    _REPO_ROOT / "runtime/streaming_lab/models",
)


@dataclass
class VisionFrameResult:
    """Single causal frame output from a lightweight 3D pose frontend."""

    kpts_24: np.ndarray | None  # (24, 3) Z-up meters, or None when undetected
    valid: bool
    latency_ms: float
    mean_conf: float = 1.0
    kpts_conf: np.ndarray | None = None  # (24,) continuous per-joint observability in [0, 1]
    kpts_2d_norm: np.ndarray | None = None  # optional (33, 3) normalized [x, y, obs] for 2D HUD


def build_smpl24_from_parts(
    *,
    l_hip: np.ndarray,
    r_hip: np.ndarray,
    l_knee: np.ndarray,
    r_knee: np.ndarray,
    l_ankle: np.ndarray,
    r_ankle: np.ndarray,
    l_toe: np.ndarray,
    r_toe: np.ndarray,
    l_sh: np.ndarray,
    r_sh: np.ndarray,
    l_el: np.ndarray,
    r_el: np.ndarray,
    l_wr: np.ndarray,
    r_wr: np.ndarray,
    head: np.ndarray,
    l_hand: np.ndarray | None = None,
    r_hand: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble standardized SMPL-24 (24, 3) array from core anatomical 3D joints."""
    k24 = np.zeros((24, 3), dtype=np.float64)
    pelvis = 0.5 * (l_hip + r_hip)
    neck = 0.5 * (l_sh + r_sh)
    k24[0] = pelvis
    k24[1] = l_hip
    k24[2] = r_hip
    k24[3] = 0.72 * pelvis + 0.28 * neck
    k24[4] = l_knee
    k24[5] = r_knee
    k24[6] = 0.45 * pelvis + 0.55 * neck
    k24[7] = l_ankle
    k24[8] = r_ankle
    k24[9] = 0.20 * pelvis + 0.80 * neck
    k24[10] = l_toe
    k24[11] = r_toe
    k24[12] = neck
    k24[13] = 0.35 * neck + 0.65 * l_sh
    k24[14] = 0.35 * neck + 0.65 * r_sh
    k24[15] = head
    k24[16] = l_sh
    k24[17] = r_sh
    k24[18] = l_el
    k24[19] = r_el
    k24[20] = l_wr
    k24[21] = r_wr
    k24[22] = l_hand if l_hand is not None else l_wr
    k24[23] = r_hand if r_hand is not None else r_wr
    return k24


def resolve_mediapipe_model_path(variant: MediaPipeVariant = "lite", model_path: Path | str | None = None) -> Path:
    """Locate a MediaPipe PoseLandmarker `.task` bundle."""
    if model_path is not None:
        p = Path(model_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"MediaPipe model not found: {p}")
    filename = f"pose_landmarker_{variant}.task"
    for d in _DEFAULT_MODEL_DIRS:
        cand = d / filename
        if cand.is_file():
            return cand
    searched = ", ".join(str(d / filename) for d in _DEFAULT_MODEL_DIRS)
    raise FileNotFoundError(f"MediaPipe model '{filename}' not found. Searched: {searched}")


def _import_mediapipe():
    try:
        import mediapipe as mp  # type: ignore[import-not-found]
        return mp
    except ImportError:
        if _RUNTIME_DEPS_FALLBACK.is_dir() and str(_RUNTIME_DEPS_FALLBACK) not in sys.path:
            sys.path.append(str(_RUNTIME_DEPS_FALLBACK))
            import mediapipe as mp  # type: ignore[import-not-found]
            return mp
        raise ImportError(
            "mediapipe is required for MediaPipePoseFrontend. Install with `pip install mediapipe`."
        ) from None


class MediaPipePoseFrontend:
    """Google MediaPipe PoseLandmarker (lite / full / heavy) in causal VIDEO mode."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        variant: MediaPipeVariant = "lite",
        input_width: int = 640,
        min_conf: float = 0.45,
        focal_scale: float = 1.0,
    ) -> None:
        mp = _import_mediapipe()
        self._mp = mp
        self.model_path = resolve_mediapipe_model_path(variant=variant, model_path=model_path)
        self.input_width = int(input_width)
        self.min_conf = float(min_conf)
        self.focal_scale = float(focal_scale)

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        opts = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_conf,
            min_pose_presence_confidence=self.min_conf,
            min_tracking_confidence=self.min_conf,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(opts)
        self._last_ts_ms = -1
        self._depth_ema: float | None = None
        self._d0: float | None = None
        self._y0: float | None = None
        self._pel_xy_ema = np.zeros(2, dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()

    def infer(self, bgr: np.ndarray, timestamp_s: float) -> VisionFrameResult:
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        if self.input_width > 0 and w > self.input_width:
            scale = self.input_width / float(w)
            frame = cv2.resize(bgr, (self.input_width, max(16, int(round(h * scale)))), interpolation=cv2.INTER_LINEAR)
        else:
            frame = bgr
        fh, fw = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(round(timestamp_s * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        res = self._landmarker.detect_for_video(mp_img, ts_ms)
        if not res.pose_world_landmarks or not res.pose_landmarks:
            return VisionFrameResult(None, False, (time.perf_counter() - t0) * 1000.0, 0.0)

        wl = res.pose_world_landmarks[0]
        il = res.pose_landmarks[0]

        pts_w = np.array([[-p.z, p.x, -p.y] for p in wl], dtype=np.float64)
        vis = np.array([float(getattr(p, "visibility", 1.0)) for p in wl], dtype=np.float64)
        pres = np.array([float(getattr(p, "presence", 1.0)) for p in wl], dtype=np.float64)
        fov = np.array([frustum_observability(float(p.x), float(p.y)) for p in il], dtype=np.float64)
        obs33 = np.clip(vis * pres * fov, 0.0, 1.0)

        upper_conf = float(np.mean(obs33[[11, 12, 13, 14]]))
        core_conf = float(np.mean(obs33[[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]))
        if max(upper_conf, core_conf) < 0.28:
            return VisionFrameResult(None, False, (time.perf_counter() - t0) * 1000.0, upper_conf)

        u_sh = 0.5 * (il[11].x + il[12].x)
        v_sh = 0.5 * (il[11].y + il[12].y)
        u_hip = 0.5 * (il[23].x + il[24].x)
        v_hip = 0.5 * (il[23].y + il[24].y)
        hip_obs = 0.5 * (obs33[23] + obs33[24])
        sh_obs = 0.5 * (obs33[11] + obs33[12])
        u_anchor = hip_obs * u_hip + (1.0 - hip_obs) * u_sh

        torso_px = math.hypot((u_sh - u_hip) * fw, (v_sh - v_hip) * fh)
        torso_m = float(np.linalg.norm(0.5 * (pts_w[11] + pts_w[12]) - 0.5 * (pts_w[23] + pts_w[24])))
        sh_px = math.hypot((il[11].x - il[12].x) * fw, (il[11].y - il[12].y) * fh)
        sh_m = float(np.linalg.norm(pts_w[11] - pts_w[12]))
        f_px = self.focal_scale * float(max(fw, fh))
        d_torso = (
            float(np.clip(f_px * torso_m / max(torso_px, 12.0), 0.7, 8.0))
            if (torso_px > 12.0 and torso_m > 0.22)
            else None
        )
        d_sh = (
            float(np.clip(f_px * sh_m / max(sh_px, 12.0), 0.7, 8.0))
            if (sh_px > 12.0 and sh_m > 0.18)
            else None
        )
        if d_torso is not None and d_sh is not None:
            w_t = hip_obs * sh_obs
            d_raw = (w_t * d_torso + (1.0 - 0.7 * w_t) * d_sh) / max(w_t + (1.0 - 0.7 * w_t), 1e-4)
        elif d_torso is not None:
            d_raw = d_torso
        elif d_sh is not None:
            d_raw = d_sh
        else:
            d_raw = self._depth_ema if self._depth_ema is not None else 2.0

        if self._depth_ema is None:
            self._depth_ema = d_raw
            self._d0 = d_raw
            self._y0 = (u_anchor - 0.5) * fw * d_raw / f_px
            self._pel_xy_ema = np.zeros(2, dtype=np.float64)
        else:
            self._depth_ema = 0.82 * self._depth_ema + 0.18 * d_raw
            lat_y = (u_anchor - 0.5) * fw * self._depth_ema / f_px - float(self._y0)
            fwd_x = -(self._depth_ema - float(self._d0))
            self._pel_xy_ema = np.array(
                [0.85 * self._pel_xy_ema[0] + 0.15 * fwd_x, 0.55 * self._pel_xy_ema[1] + 0.45 * lat_y],
                dtype=np.float64,
            )

        k24 = build_smpl24_from_parts(
            l_hip=pts_w[23],
            r_hip=pts_w[24],
            l_knee=pts_w[25],
            r_knee=pts_w[26],
            l_ankle=pts_w[27],
            r_ankle=pts_w[28],
            l_toe=pts_w[31],
            r_toe=pts_w[32],
            l_sh=pts_w[11],
            r_sh=pts_w[12],
            l_el=pts_w[13],
            r_el=pts_w[14],
            l_wr=pts_w[15],
            r_wr=pts_w[16],
            head=pts_w[0],
            l_hand=pts_w[19],
            r_hand=pts_w[20],
        )
        k24_conf = assemble_smpl24_conf(
            l_hip=float(obs33[23]),
            r_hip=float(obs33[24]),
            l_knee=float(obs33[25]),
            r_knee=float(obs33[26]),
            l_ankle=float(obs33[27]),
            r_ankle=float(obs33[28]),
            l_toe=float(obs33[31]),
            r_toe=float(obs33[32]),
            l_sh=float(obs33[11]),
            r_sh=float(obs33[12]),
            l_el=float(obs33[13]),
            r_el=float(obs33[14]),
            l_wr=float(obs33[15]),
            r_wr=float(obs33[16]),
            head=float(obs33[0]),
        )
        k24[:, 0] += self._pel_xy_ema[0]
        k24[:, 1] += self._pel_xy_ema[1]

        foot_obs = float(max(obs33[27], obs33[28], obs33[31], obs33[32]))
        min_foot_z = float(min(k24[7, 2], k24[8, 2], k24[10, 2], k24[11, 2]))
        pel_z_from_feet = float(k24[0, 2] - min_foot_z)
        w_f = float(np.clip(foot_obs, 0.0, 1.0)) if (0.35 <= pel_z_from_feet <= 1.35) else 0.0
        k24[:, 2] += w_f * (-min_foot_z) + (1.0 - w_f) * (0.90 - float(k24[0, 2]))

        k2d_norm = np.array([[p.x, p.y, float(obs33[i])] for i, p in enumerate(il)], dtype=np.float32)
        return VisionFrameResult(
            k24,
            True,
            (time.perf_counter() - t0) * 1000.0,
            max(upper_conf, core_conf),
            kpts_conf=k24_conf,
            kpts_2d_norm=k2d_norm,
        )
