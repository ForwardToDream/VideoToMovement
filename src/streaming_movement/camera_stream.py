"""Camera input stream abstractions for causal real-time and simulated streaming.

Provides a unified frame-by-frame ``CameraFrame`` interface shared by:
  - ``SimulatedVideoCameraStream``    : Feeds an RGB video file strictly one frame at a time
                                        as a simulated camera sensor (with optional target FPS,
                                        frame drops, timestamp jitter, and real-time pacing).
  - ``SimulatedSkeletonCameraStream`` : Feeds a cached 3D ``motion.npz`` strictly one frame at a
                                        time as a simulated 3D pose sensor stream.
  - ``LiveWebcamStream``              : Reads live BGR frames from a local V4L2/OpenCV camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Iterator, Optional

import cv2
import numpy as np

from video_to_movement.common import HumanMotionData, load_human_motion


@dataclass(frozen=True)
class CameraFrame:
    """Single strictly-causal sensor packet emitted by a camera stream."""

    frame_index: int
    timestamp_s: float
    frame_bgr: Optional[np.ndarray] = None
    kpts_24: Optional[np.ndarray] = None
    kpts_conf: Optional[np.ndarray] = None
    valid: bool = True


@dataclass(frozen=True)
class SimulatedCameraConfig:
    """Sensor simulation controls for reproducing real camera timing and edge jitter."""

    target_fps: Optional[float] = None
    realtime_pacing: bool = False
    max_duration_s: Optional[float] = None
    max_frames: Optional[int] = None
    drop_rate: float = 0.0
    timestamp_jitter_ms: float = 0.0
    seed: int = 42


class SimulatedVideoCameraStream:
    """Simulate a monocular RGB camera by streaming an MP4/AVI file strictly causally."""

    def __init__(
        self,
        video_path: str | Path,
        cfg: SimulatedCameraConfig | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.cfg = cfg or SimulatedCameraConfig()
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self._cap: Optional[cv2.VideoCapture] = None
        self.source_fps: float = 30.0
        self.effective_fps: float = 30.0
        self.frame_size: tuple[int, int] = (0, 0)

    def open(self) -> "SimulatedVideoCameraStream":
        if self._cap is not None:
            return self
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not np.isfinite(fps) or fps < 1.0 or fps > 240.0:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._cap = cap
        self.source_fps = fps
        self.effective_fps = float(self.cfg.target_fps) if self.cfg.target_fps and self.cfg.target_fps > 0 else fps
        self.frame_size = (w, h)
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "SimulatedVideoCameraStream":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[CameraFrame]:
        self.open()
        assert self._cap is not None
        rng = np.random.default_rng(self.cfg.seed)
        src_dt = 1.0 / max(self.source_fps, 1e-3)
        out_dt = 1.0 / max(self.effective_fps, 1e-3)

        emitted = 0
        src_idx = 0
        next_emit_t = 0.0
        last_ts = -1.0
        wall_t0 = time.perf_counter()

        while True:
            ok, bgr = self._cap.read()
            if not ok:
                break
            src_t = src_idx * src_dt
            src_idx += 1

            if self.cfg.max_duration_s is not None and src_t > self.cfg.max_duration_s + 1e-9:
                break
            if self.cfg.target_fps and self.cfg.target_fps > 0 and src_t + 1e-9 < next_emit_t:
                continue

            next_emit_t = src_t + out_dt if (self.cfg.target_fps and self.cfg.target_fps > 0) else src_t + src_dt

            # Optional simulated frame drop (skip emitting, preserving realistic clock jump)
            if emitted > 0 and self.cfg.drop_rate > 0.0 and float(rng.random()) < self.cfg.drop_rate:
                continue

            jitter_s = (
                float(rng.normal(0.0, self.cfg.timestamp_jitter_ms * 1e-3))
                if (emitted > 0 and self.cfg.timestamp_jitter_ms > 0.0)
                else 0.0
            )
            ts = max(src_t + jitter_s, last_ts + 0.002) if last_ts >= 0.0 else src_t
            last_ts = ts

            if self.cfg.realtime_pacing and emitted > 0:
                rem = (wall_t0 + ts) - time.perf_counter()
                if rem > 0.001:
                    time.sleep(rem)

            yield CameraFrame(frame_index=emitted, timestamp_s=float(ts), frame_bgr=bgr, valid=True)
            emitted += 1
            if self.cfg.max_frames is not None and emitted >= self.cfg.max_frames:
                break


class SimulatedSkeletonCameraStream:
    """Simulate a 3D pose camera stream by feeding a cached ``motion.npz`` frame-by-frame."""

    def __init__(
        self,
        motion_or_path: HumanMotionData | str | Path,
        cfg: SimulatedCameraConfig | None = None,
    ) -> None:
        self.cfg = cfg or SimulatedCameraConfig()
        self.motion_path: Optional[Path] = None
        if isinstance(motion_or_path, HumanMotionData):
            self.motion = motion_or_path
        else:
            self.motion_path = Path(motion_or_path)
            self.motion = load_human_motion(self.motion_path)
        if self.motion.keypoints_3d is None:
            raise ValueError("SimulatedSkeletonCameraStream requires HumanMotionData.keypoints_3d (T, 24, 3).")
        self.source_fps = float(self.motion.fps)
        self.effective_fps = (
            float(self.cfg.target_fps) if self.cfg.target_fps and self.cfg.target_fps > 0 else self.source_fps
        )

    def __enter__(self) -> "SimulatedSkeletonCameraStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __iter__(self) -> Iterator[CameraFrame]:
        assert self.motion.keypoints_3d is not None
        kpts = np.asarray(self.motion.keypoints_3d, dtype=np.float64)
        rng = np.random.default_rng(self.cfg.seed)
        src_dt = 1.0 / max(self.source_fps, 1e-3)
        out_dt = 1.0 / max(self.effective_fps, 1e-3)
        emitted = 0
        next_emit_t = 0.0
        last_ts = -1.0
        wall_t0 = time.perf_counter()

        for i in range(kpts.shape[0]):
            src_t = i * src_dt
            if self.cfg.max_duration_s is not None and src_t > self.cfg.max_duration_s + 1e-9:
                break
            if self.cfg.target_fps and self.cfg.target_fps > 0 and src_t + 1e-9 < next_emit_t:
                continue
            next_emit_t = src_t + out_dt if (self.cfg.target_fps and self.cfg.target_fps > 0) else src_t + src_dt

            if emitted > 0 and self.cfg.drop_rate > 0.0 and float(rng.random()) < self.cfg.drop_rate:
                continue

            jitter_s = (
                float(rng.normal(0.0, self.cfg.timestamp_jitter_ms * 1e-3))
                if (emitted > 0 and self.cfg.timestamp_jitter_ms > 0.0)
                else 0.0
            )
            ts = max(src_t + jitter_s, last_ts + 0.002) if last_ts >= 0.0 else src_t
            last_ts = ts

            if self.cfg.realtime_pacing and emitted > 0:
                rem = (wall_t0 + ts) - time.perf_counter()
                if rem > 0.001:
                    time.sleep(rem)

            yield CameraFrame(
                frame_index=emitted,
                timestamp_s=float(ts),
                kpts_24=kpts[i].copy(),
                kpts_conf=None,
                valid=bool(np.all(np.isfinite(kpts[i]))),
            )
            emitted += 1
            if self.cfg.max_frames is not None and emitted >= self.cfg.max_frames:
                break


class LiveWebcamStream:
    """Real-time local webcam stream emitting ``CameraFrame`` packets with monotonic timestamps."""

    def __init__(
        self,
        device_index: int = 0,
        *,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
    ) -> None:
        self.device_index = int(device_index)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> "LiveWebcamStream":
        if self._cap is not None:
            return self
        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera device index {self.device_index}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "LiveWebcamStream":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read(self) -> Optional[CameraFrame]:
        self.open()
        assert self._cap is not None
        ok, bgr = self._cap.read()
        if not ok:
            return None
        return CameraFrame(frame_index=0, timestamp_s=time.perf_counter(), frame_bgr=bgr, valid=True)
