"""Reusable vision inference cache organized by vision backend and source video."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from video_to_movement.common import (
    HumanMotionData,
    load_human_motion,
    save_human_motion,
)

from .config import (
    SAM3DBODY_BACKEND,
    SAM3DBODY_INPUT_PADDING,
    VISION_POSTPROCESS_VERSION,
    VisionConfig,
    file_sha256,
    inference_params_fingerprint,
    vision_inference_params,
    vision_postprocess_fingerprint,
)

DEFAULT_VISION_STORE = Path("data/vision_motions")
DEFAULT_RAW_VIDEOS_DIR = Path("data/raw_videos")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")

_BACKEND_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")


def _safe_backend_name(backend: str) -> str:
    if not _BACKEND_RE.fullmatch(backend):
        raise ValueError(f"Invalid vision backend name: {backend!r}")
    return backend


def vision_entry_dir(
    video_path: str | Path,
    backend: str = SAM3DBODY_BACKEND,
    store_root: str | Path = DEFAULT_VISION_STORE,
    raw_videos_root: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> Path:
    """Resolve deterministic cache directory under data/vision_motions/<backend>/..."""
    clean_backend = _safe_backend_name(backend)
    video = Path(video_path)
    store = Path(store_root)
    raw_root = Path(raw_videos_root)

    try:
        rel = video.resolve().relative_to(raw_root.resolve())
        return store / clean_backend / rel.with_suffix("")
    except ValueError:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", video.stem).strip("-")[:40] or "video"
        short_hash = file_sha256(video)[:8] if video.is_file() else "nosrc"
        return store / clean_backend / "custom" / f"{slug}-{short_hash}"


def read_vision_meta(entry_dir: str | Path) -> dict[str, Any] | None:
    """Read provenance meta.json from a vision cache entry directory if present."""
    meta_path = Path(entry_dir) / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def save_vision_cache_entry(
    entry_dir: str | Path,
    video_path: str | Path,
    motion: HumanMotionData,
    *,
    bvh_path: str | Path | None = None,
    preview_path: str | Path | None = None,
    backend: str | Path | None = None,
) -> Path:
    """Persist motion.npz, optional BVH/preview, and atomic meta.json into entry_dir."""
    out_dir = Path(entry_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_backend = _safe_backend_name(
        str(backend or (motion.metadata or {}).get("backend") or SAM3DBODY_BACKEND)
    )

    motion_dst = out_dir / "motion.npz"
    save_human_motion(motion, motion_dst)

    bvh_name: str | None = None
    bvh_sha: str | None = None
    if bvh_path is not None and Path(bvh_path).is_file():
        bvh_src = Path(bvh_path)
        bvh_dst = out_dir / "motion_lafan1.bvh"
        if bvh_src.resolve() != bvh_dst.resolve():
            shutil.copyfile(bvh_src, bvh_dst)
        bvh_name = bvh_dst.name
        bvh_sha = file_sha256(bvh_dst)

    preview_name: str | None = None
    if preview_path is not None and Path(preview_path).is_file():
        prev_src = Path(preview_path)
        prev_dst = out_dir / "preview_2d3d.jpg"
        if prev_src.resolve() != prev_dst.resolve():
            shutil.copyfile(prev_src, prev_dst)
        preview_name = prev_dst.name

    src_video = Path(video_path)
    mmeta = motion.metadata or {}
    meta = {
        "schema_version": 2,
        "backend": resolved_backend,
        "source_video": _display_path(src_video),
        "source_sha256": file_sha256(src_video) if src_video.is_file() else None,
        "inference_padding": mmeta.get("inference_padding"),
        "inference_fingerprint": mmeta.get("inference_fingerprint"),
        "inference_params": mmeta.get("inference_params"),
        "bvh_sha256": bvh_sha or mmeta.get("bvh_sha256"),
        "postprocess_version": mmeta.get("postprocess_version"),
        "postprocess_fingerprint": mmeta.get("postprocess_fingerprint"),
        "fps": float(motion.fps),
        "num_frames": int(motion.root_transl.shape[0]),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "motion_file": motion_dst.name,
        "bvh_file": bvh_name,
        "preview_file": preview_name,
    }
    meta_dst = out_dir / "meta.json"
    tmp_meta = meta_dst.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_dst)
    return motion_dst


def is_postprocess_current(
    motion: HumanMotionData,
    vision_config: VisionConfig | None = None,
) -> bool:
    """Check whether a cached HumanMotionData matches the active postprocess version & config."""
    meta = motion.metadata or {}
    if meta.get("postprocess_version") != VISION_POSTPROCESS_VERSION:
        return False
    expected_fp = vision_postprocess_fingerprint(vision_config)
    return meta.get("postprocess_fingerprint") == expected_fp


def cache_hashes_match(
    video: Path, bvh: Path, meta: dict[str, Any], motion_meta: dict[str, Any],
) -> bool:
    """Check both provenance records before reusing or regenerating a cached motion."""
    if not video.is_file() or meta.get("source_sha256") != file_sha256(video):
        return False
    if not bvh.is_file():
        return not meta.get("bvh_file")  # Allow NPZ-only exports.
    digest = meta.get("bvh_sha256")
    return bool(digest and digest == motion_meta.get("bvh_sha256", digest) == file_sha256(bvh))


def _entry_inference_matches(
    meta: dict[str, Any], motion_meta: dict[str, Any], vision_config: VisionConfig | None,
) -> bool:
    if meta.get("inference_padding") != SAM3DBODY_INPUT_PADDING:
        return False
    params = vision_inference_params(vision_config)
    if meta.get("inference_params") != params:
        return False
    expected = inference_params_fingerprint(params)
    return meta.get("inference_fingerprint") == expected == motion_meta.get("inference_fingerprint", expected)


def load_cached_vision_bvh(
    video_path: str | Path,
    backend: str = SAM3DBODY_BACKEND,
    store_root: str | Path = DEFAULT_VISION_STORE,
    raw_videos_root: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    *,
    verify_sha256: bool = True,
    require_current_preprocessing: bool = True,
    vision_config: VisionConfig | None = None,
) -> tuple[Path, Path] | None:
    """Layer-1 cache lookup: return (bvh_path, entry_dir) if raw inference BVH matches config."""
    entry_dir = vision_entry_dir(
        video_path=video_path,
        backend=backend,
        store_root=store_root,
        raw_videos_root=raw_videos_root,
    )
    bvh_file = entry_dir / "motion_lafan1.bvh"
    if not bvh_file.is_file():
        return None

    meta = read_vision_meta(entry_dir) or {}
    motion_file = entry_dir / "motion.npz"
    motion_meta = (load_human_motion(motion_file).metadata or {}) if motion_file.is_file() else {}
    if verify_sha256 and not cache_hashes_match(Path(video_path), bvh_file, meta, motion_meta):
        return None
    if require_current_preprocessing and not _entry_inference_matches(meta, motion_meta, vision_config):
        return None
    return bvh_file, entry_dir


def load_cached_vision_motion(
    video_path: str | Path,
    backend: str = SAM3DBODY_BACKEND,
    store_root: str | Path = DEFAULT_VISION_STORE,
    raw_videos_root: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    *,
    verify_sha256: bool = True,
    require_current_preprocessing: bool = False,
    require_current_postprocess: bool = False,
    vision_config: VisionConfig | None = None,
) -> tuple[HumanMotionData, Path] | None:
    """Layer-2 cache lookup: load standardized motion.npz if source, inference & postprocess match."""
    entry_dir = vision_entry_dir(
        video_path=video_path,
        backend=backend,
        store_root=store_root,
        raw_videos_root=raw_videos_root,
    )
    motion_file = entry_dir / "motion.npz"
    if not motion_file.is_file():
        return None

    meta = read_vision_meta(entry_dir) or {}
    motion = load_human_motion(motion_file)
    motion_meta = motion.metadata or {}
    if verify_sha256 and not cache_hashes_match(
        Path(video_path), entry_dir / "motion_lafan1.bvh", meta, motion_meta
    ):
        return None
    if require_current_preprocessing and not _entry_inference_matches(meta, motion_meta, vision_config):
        return None
    if require_current_postprocess and not is_postprocess_current(motion, vision_config):
        return None
    return motion, entry_dir


def discover_videos(target: str | Path) -> list[Path]:
    """Expand a video file or directory tree into a sorted list of video paths."""
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Video path not found: {root}")
    if root.is_file():
        return [root]
    ext_set = set(VIDEO_EXTENSIONS)
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set
    )


def discover_vision_motions(
    target: str | Path,
    *,
    backend: str | None = None,
) -> list[Path]:
    """Expand a motion.npz file or cache directory into a sorted list of motion.npz files."""
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Vision motion path not found: {root}")
    if root.is_file():
        return [root]

    search_root = root
    if backend is not None:
        clean_backend = _safe_backend_name(backend)
        candidate = root / clean_backend
        if candidate.is_dir():
            search_root = candidate

    motions = sorted(p for p in search_root.rglob("motion.npz") if p.is_file())
    if backend is not None and search_root == root:
        clean_backend = _safe_backend_name(backend)
        filtered: list[Path] = []
        for motion_file in motions:
            meta = read_vision_meta(motion_file.parent)
            if meta is not None and meta.get("backend"):
                if meta.get("backend") == clean_backend:
                    filtered.append(motion_file)
            elif clean_backend in motion_file.parts:
                filtered.append(motion_file)
        return filtered
    return motions


def resolve_source_video_for_motion(
    motion_path: str | Path,
    motion: HumanMotionData | None = None,
) -> Path | None:
    """Locate original source video recorded in sibling meta.json or motion.metadata."""
    mpath = Path(motion_path)
    candidates: list[Any] = []
    meta = read_vision_meta(mpath.parent)
    if meta and meta.get("source_video"):
        candidates.append(meta["source_video"])
    if motion is not None and motion.metadata and motion.metadata.get("source_video"):
        candidates.append(motion.metadata["source_video"])

    for raw in candidates:
        p = Path(str(raw))
        if p.is_file():
            return p
    return None
