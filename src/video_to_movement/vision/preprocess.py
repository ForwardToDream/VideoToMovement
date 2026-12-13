"""Video metadata probing and true-FPS resampling via ffprobe / ffmpeg."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class VideoMeta:
    """Metadata of an input video stream."""

    path: Path
    codec_name: str
    width: int
    height: int
    fps: float
    duration_s: float
    nb_frames: int


def _parse_optional_float(val: object, default: float = 0.0) -> float:
    if val is None or val in {"", "N/A"}:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_optional_int(val: object, default: int = 0) -> int:
    if val is None or val in {"", "N/A"}:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _parse_fps(s: dict) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = str(s.get(key) or "").strip()
        if not raw or raw in {"0", "0/0", "0/1", "N/A"}:
            continue
        try:
            frac = Fraction(raw)
            if frac > 0:
                return float(frac)
        except (ValueError, ZeroDivisionError):
            continue
    return 30.0


def probe_video(video_path: str | Path) -> VideoMeta:
    """Inspect a video file with ffprobe and return VideoMeta."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {res.stderr.strip()}")

    streams = json.loads(res.stdout or "{}").get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {path}")
    s = streams[0]

    fps = _parse_fps(s)
    duration_s = _parse_optional_float(s.get("duration"), 0.0)
    nb_frames = _parse_optional_int(s.get("nb_frames"), round(duration_s * fps))

    return VideoMeta(
        path=path,
        codec_name=str(s.get("codec_name", "unknown")),
        width=int(s["width"]),
        height=int(s["height"]),
        fps=fps,
        duration_s=duration_s,
        nb_frames=nb_frames,
    )


def resample_video_to_fps(
    src_path: str | Path,
    dst_path: str | Path,
    target_fps: float = 30.0,
    *,
    src_meta: VideoMeta | None = None,
) -> Path:
    """Resample video to exact target_fps via ffmpeg (time-consistent frame drop/dup).

    If source FPS already matches target_fps (within 0.2 Hz), returns src_path directly.
    The output is generated from the current source on every call that needs resampling.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    meta = src_meta if src_meta is not None else probe_video(src)
    if abs(meta.fps - target_fps) <= 0.2:
        return src

    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent, prefix=".resample-") as directory:
        tmp_dst = Path(directory) / dst.name
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(src), "-vf", f"fps={target_fps:.6f}",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", str(tmp_dst),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg resample failed for {src}: {res.stderr.strip()}")
        tmp_dst.replace(dst)
    return dst


def pad_video_to_square(
    src_path: str | Path,
    dst_path: str | Path,
    frame_size: tuple[int, int],
) -> Path:
    """Keep every source pixel and center the frame on a square black canvas."""
    src, dst = Path(src_path), Path(dst_path)
    width, height = frame_size
    side = (max(width, height) + 1) // 2 * 2
    if width == height == side:
        return src

    cmd = [
        "ffmpeg", "-v", "error", "-i", str(src),
        "-vf", f"pad={side}:{side}:(ow-iw)/2:(oh-ih)/2:color=black",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg padding failed for {src}: {res.stderr.strip()}")
    return dst
