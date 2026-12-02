"""OpenMMLab rtmlib Wholebody3d (RTMW3D) single-person video mocap backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from ..config import RTMW3DConfig
from ..preprocess import probe_video
from .base import RawVisionPrediction


def _ensure_cuda_lib_paths() -> None:
    """Preload pip-installed CUDA/cuDNN libraries in .venv if present."""
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass


def _resolve_device(requested: str) -> str:
    """Resolve 'auto' to 'cuda' if CUDAExecutionProvider can initialize, else 'cpu'."""
    if requested == "cpu":
        return "cpu"
    _ensure_cuda_lib_paths()
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            # Verify shared libraries actually load by checking nvidia packages or trying session
            import ctypes

            for lib_name in ("libcublasLt.so.13", "libcublasLt.so.12"):
                try:
                    ctypes.CDLL(lib_name)
                    return "cuda"
                except OSError:
                    continue
            # Also check site-packages nvidia/*/lib
            venv_site = Path(ort.__file__).resolve().parents[1]
            nvidia_libs = list((venv_site / "nvidia").glob("*/lib/*.so*")) if (venv_site / "nvidia").is_dir() else []
            if nvidia_libs:
                dirs = sorted({str(p.parent) for p in nvidia_libs})
                old = os.environ.get("LD_LIBRARY_PATH", "")
                os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + ([old] if old else []))
                return "cuda"
    except Exception:
        pass
    return "cpu"


def _select_primary_person(
    kpts_2d: np.ndarray,
    scores: np.ndarray,
    img_wh: Tuple[int, int],
) -> int:
    """Pick the single dancer closest to frame center with largest area & confidence."""
    n = kpts_2d.shape[0]
    if n == 1:
        return 0
    w, h = img_wh
    cx, cy = 0.5 * w, 0.5 * h
    best_idx = 0
    best_score = -1e9
    for i in range(n):
        pts = kpts_2d[i, :17]
        sc = scores[i, :17]
        valid = sc > 0.2
        if not np.any(valid):
            continue
        p = pts[valid]
        area = float((p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min()))
        center_dist = float(np.hypot(p[:, 0].mean() - cx, p[:, 1].mean() - cy)) / max(w, h)
        mean_conf = float(sc[valid].mean())
        val = (area / max(w * h, 1.0)) * 4.0 + mean_conf - center_dist
        if val > best_score:
            best_score = val
            best_idx = i
    return best_idx


def _interpolate_missing_frames(
    arr: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
    """Linearly fill any frames where detector missed the subject."""
    if np.all(valid_mask):
        return arr
    if not np.any(valid_mask):
        raise RuntimeError("No human detections found in any video frame.")
    t_len = arr.shape[0]
    idx = np.arange(t_len)
    good_idx = idx[valid_mask]
    out = arr.copy()
    flat = out.reshape(t_len, -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(idx, good_idx, flat[valid_mask, col])
    return out


class RTMW3DBackend:
    """VisionBackend powered by rtmlib.Wholebody3d (YOLOX + RTMW3D-x)."""

    name = "rtmw3d"

    def __init__(self, cfg: RTMW3DConfig | None = None) -> None:
        self.cfg = cfg or RTMW3DConfig()
        self.device = _resolve_device(self.cfg.device)
        self._tracker = None

    def _get_tracker(self):
        if self._tracker is None:
            from rtmlib import PoseTracker, Wholebody3d

            self._tracker = PoseTracker(
                Wholebody3d,
                mode=self.cfg.mode,
                det_frequency=self.cfg.det_frequency,
                tracking=self.cfg.tracking,
                backend=self.cfg.backend,
                device=self.device,
            )
        return self._tracker

    def extract(self, video_path: Path, fps: float) -> RawVisionPrediction:
        meta = probe_video(video_path)
        tracker = self._get_tracker()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        k2_list = []
        k3_list = []
        sc_list = []
        valid_list = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                k3, sc, _, k2 = tracker(frame)
                if k3 is None or len(k3) == 0:
                    k2_list.append(np.zeros((133, 2), dtype=np.float32))
                    k3_list.append(np.zeros((133, 3), dtype=np.float32))
                    sc_list.append(np.zeros((133,), dtype=np.float32))
                    valid_list.append(False)
                    continue

                p_idx = _select_primary_person(k2, sc, (meta.width, meta.height))
                k2_list.append(np.asarray(k2[p_idx], dtype=np.float32))
                k3_list.append(np.asarray(k3[p_idx], dtype=np.float32))
                sc_list.append(np.asarray(sc[p_idx], dtype=np.float32))
                valid_list.append(True)
        finally:
            cap.release()

        valid_mask = np.asarray(valid_list, dtype=bool)
        k2_arr = _interpolate_missing_frames(np.stack(k2_list, axis=0), valid_mask)
        k3_arr = _interpolate_missing_frames(np.stack(k3_list, axis=0), valid_mask)
        sc_arr = np.stack(sc_list, axis=0)

        return RawVisionPrediction(
            fps=float(fps),
            keypoints_2d=k2_arr,
            keypoints_3d=k3_arr,
            scores=sc_arr,
            keypoint_format="coco_wholebody_133",
            image_size_wh=(meta.width, meta.height),
            source_video=str(video_path),
            metadata={
                "backend": self.name,
                "device": self.device,
                "mode": self.cfg.mode,
                "detected_frames": int(valid_mask.sum()),
                "total_frames": int(len(valid_mask)),
            },
        )
