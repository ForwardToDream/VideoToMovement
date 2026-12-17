"""Deterministic generator for dirty, noisy, occluded, and partial-body stress datasets.

Produces reusable benchmark data compatible with both:
  - Offline pipeline (`python -m video_to_movement.pipeline --motion <out>/motion.npz`)
  - Streaming pipeline (`python -m streaming_movement --video <out>/<scenario>.mp4`)

3D motion corruption scenarios (`--input <motion.npz | dir>`):
  - lower_body_hallucination : wild splits/folded legs above hips + hallucination noise
  - heavy_depth_jitter       : severe monocular depth tremor (X_w) + depth breathing
  - burst_glitches_lr_flip   : 1-2 frame 0.55 m limb teleports + brief L<->R swaps
  - low_fps_stutter          : irregular 8-12 Hz edge frame-drop stutter (zero-order hold)
  - combo_partial_and_jitter : simultaneous lower hallucination + depth jitter + arm glitches

RGB video occlusion/framing scenarios (`--video <video.mp4>`):
  - waist_up_crop            : tight waist-up camera framing (legs outside FOV)
  - desk_occluder            : solid desk occluding everything below waist
  - walk_in_out_zoom         : smooth Full -> Waist-Up -> Full camera zoom
  - one_side_occluded        : vertical pillar blocking right half of person mid-clip
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from video_to_movement.common import HumanMotionData, load_human_motion, save_human_motion

MOTION_SCENARIOS: Tuple[str, ...] = (
    "lower_body_hallucination",
    "heavy_depth_jitter",
    "burst_glitches_lr_flip",
    "low_fps_stutter",
    "combo_partial_and_jitter",
)

VIDEO_SCENARIOS: Tuple[str, ...] = (
    "waist_up_crop",
    "desk_occluder",
    "walk_in_out_zoom",
    "one_side_occluded",
)


def corrupt_lower_body_hallucination(k3: np.ndarray, fps: float, *, seed: int = 42) -> np.ndarray:
    """Inject severe lower-body splits, folded knees above hips, and hallucination noise."""
    rng = np.random.default_rng(seed)
    out = np.asarray(k3, dtype=np.float64).copy()
    t_len = out.shape[0]
    dur = (t_len - 1) / max(fps, 1.0)
    t_lo = 2.0 if dur >= 10.0 else 0.20 * dur
    t_hi = 8.0 if dur >= 10.0 else 0.80 * dur
    for t in range(t_len):
        ts = t / max(fps, 1.0)
        if t_lo <= ts <= t_hi:
            phase = 2.0 * math.pi * 1.4 * (ts - t_lo)
            out[t, 4] = out[t, 0] + np.array([0.35 * math.sin(phase), 0.45, 0.20])
            out[t, 7] = out[t, 0] + np.array([-0.40 * math.cos(phase), 0.85, 0.35])
            out[t, 10] = out[t, 7] + np.array([0.15, 0.0, 0.0])
            out[t, 5] = out[t, 0] + np.array([-0.25 * math.cos(phase), -0.50, -0.15])
            out[t, 8] = out[t, 0] + np.array([0.55 * math.sin(phase * 2.1), -0.95, 0.15]) + rng.normal(0.0, 0.12, 3)
            out[t, 11] = out[t, 8] + np.array([0.15, 0.0, 0.0])
    return out


def corrupt_heavy_depth_jitter(k3: np.ndarray, fps: float, *, seed: int = 101) -> np.ndarray:
    """Inject anisotropic monocular depth tremor (X_w) + image jitter + low-freq depth breathing."""
    rng = np.random.default_rng(seed)
    out = np.asarray(k3, dtype=np.float64).copy()
    t_len, n_j, _ = out.shape
    for t in range(t_len):
        ts = t / max(fps, 1.0)
        noise = np.column_stack(
            [
                rng.normal(0.0, 0.085, size=n_j),
                rng.normal(0.0, 0.018, size=n_j),
                rng.normal(0.0, 0.018, size=n_j),
            ]
        )
        breath_x = 0.14 * math.sin(2.0 * math.pi * 0.75 * ts) + 0.06 * math.sin(2.0 * math.pi * 2.3 * ts)
        out[t] += noise
        out[t, :, 0] += breath_x
    return out


def corrupt_burst_glitches_lr_flip(k3: np.ndarray, fps: float, *, seed: int = 202) -> np.ndarray:
    """Inject 1-2 frame 0.55 m single-limb teleports and brief 2-frame L<->R identity flips."""
    del fps
    rng = np.random.default_rng(seed)
    out = np.asarray(k3, dtype=np.float64).copy()
    n = out.shape[0]
    if n < 10:
        return out
    margin = min(15, max(2, n // 6))
    pool = np.arange(margin, max(margin + 1, n - margin))
    n_glitches = min(10, max(1, len(pool) // 10))
    glitch_frames = rng.choice(pool, size=min(n_glitches, len(pool)), replace=False)
    for gf in glitch_frames:
        dur = int(rng.integers(1, 3))
        limbs = rng.choice([7, 8, 18, 19, 20, 21], size=2, replace=False)
        jump = rng.normal(0.0, 0.45, size=(len(limbs), 3))
        jump[:, 0] += rng.choice([-0.55, 0.55], size=len(limbs))
        for t in range(int(gf), min(n, int(gf) + dur)):
            out[t, limbs] += jump

    for frac in (0.28, 0.56, 0.78):
        ff = int(frac * n)
        for t in range(ff, min(n, ff + 2)):
            for a, b in ((18, 19), (20, 21), (4, 5), (7, 8)):
                tmp = out[t, a].copy()
                out[t, a] = out[t, b]
                out[t, b] = tmp
    return out


def corrupt_low_fps_stutter(k3: np.ndarray, fps: float, *, seed: int = 303) -> np.ndarray:
    """Simulate irregular 8-12 Hz edge compute frame drops via deterministic zero-order hold."""
    del fps
    rng = np.random.default_rng(seed)
    out = np.asarray(k3, dtype=np.float64).copy()
    n = out.shape[0]
    i = 0
    while i < n:
        hold = int(rng.choice([2, 3, 4], p=[0.30, 0.45, 0.25]))
        end = min(n, i + hold)
        out[i:end] = out[i]
        i = end
    return out


def apply_motion_corruption(
    motion: HumanMotionData,
    scenario: str,
    *,
    seed: int = 42,
) -> HumanMotionData:
    """Apply a named deterministic corruption scenario to a ``HumanMotionData`` clip."""
    if motion.keypoints_3d is None:
        raise ValueError("Input HumanMotionData must contain keypoints_3d (T, 24, 3).")
    k3 = np.asarray(motion.keypoints_3d, dtype=np.float64)
    fps = float(motion.fps)

    if scenario == "lower_body_hallucination":
        k_out = corrupt_lower_body_hallucination(k3, fps, seed=seed)
    elif scenario == "heavy_depth_jitter":
        k_out = corrupt_heavy_depth_jitter(k3, fps, seed=seed)
    elif scenario == "burst_glitches_lr_flip":
        k_out = corrupt_burst_glitches_lr_flip(k3, fps, seed=seed)
    elif scenario == "low_fps_stutter":
        k_out = corrupt_low_fps_stutter(k3, fps, seed=seed)
    elif scenario == "combo_partial_and_jitter":
        k_tmp = corrupt_lower_body_hallucination(k3, fps, seed=seed)
        k_tmp = corrupt_heavy_depth_jitter(k_tmp, fps, seed=seed + 100)
        k_out = corrupt_burst_glitches_lr_flip(k_tmp, fps, seed=seed + 200)
    else:
        raise ValueError(f"Unknown motion corruption scenario: {scenario!r}. Choose from {MOTION_SCENARIOS}")

    meta = dict(motion.metadata or {})
    meta.update(
        {
            "synthetic_corrupted": True,
            "corruption_scenario": scenario,
            "corruption_seed": int(seed),
        }
    )
    return replace(
        motion,
        root_transl=k_out[:, 0, :].astype(np.float32),
        keypoints_3d=k_out.astype(np.float32),
        metadata=meta,
    )


def transform_bgr_frame(
    bgr: np.ndarray,
    scenario: str,
    t_s: float,
    duration_s: float,
    bbox: Tuple[int, int, int, int],
    *,
    out_size: Tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Apply realistic camera crop or physical occluder to a BGR video frame."""
    import cv2

    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    bh = max(y1 - y0, 64)
    bw = max(x1 - x0, 64)
    cx = 0.5 * (x0 + x1)

    if scenario == "waist_up_crop":
        cy0 = max(0, y0 - int(0.12 * bh))
        cy1 = min(h, y0 + int(0.56 * bh))
        crop_h = max(32, cy1 - cy0)
        crop_w = min(w, max(32, int(round(crop_h * (w / float(max(h, 1)))))))
        cx0 = max(0, min(w - crop_w, int(round(cx - 0.5 * crop_w))))
        return cv2.resize(bgr[cy0:cy1, cx0 : cx0 + crop_w], out_size, interpolation=cv2.INTER_LINEAR)

    if scenario == "desk_occluder":
        out = bgr.copy()
        desk_y = min(h - 1, y0 + int(0.54 * bh))
        out[desk_y:, :] = (52, 68, 86)
        cv2.line(out, (0, desk_y), (w, desk_y), (90, 115, 140), 4)
        return cv2.resize(out, out_size, interpolation=cv2.INTER_LINEAR)

    if scenario == "walk_in_out_zoom":
        u = t_s / max(duration_s, 1e-3)
        if u < 0.25:
            z = 0.0
        elif u < 0.35:
            z = 0.5 - 0.5 * math.cos(math.pi * (u - 0.25) / 0.10)
        elif u < 0.65:
            z = 1.0
        elif u < 0.75:
            z = 0.5 + 0.5 * math.cos(math.pi * (u - 0.65) / 0.10)
        else:
            z = 0.0
        cy0 = int(round(z * max(0, y0 - int(0.12 * bh))))
        cy1 = int(round((1.0 - z) * h + z * min(h, y0 + int(0.56 * bh))))
        crop_h = max(32, cy1 - cy0)
        crop_w = min(w, max(32, int(round(crop_h * (w / float(max(h, 1)))))))
        cx0 = max(0, min(w - crop_w, int(round(z * (cx - 0.5 * crop_w)))))
        return cv2.resize(bgr[cy0:cy1, cx0 : cx0 + crop_w], out_size, interpolation=cv2.INTER_LINEAR)

    if scenario == "one_side_occluded":
        out = bgr.copy()
        u = t_s / max(duration_s, 1e-3)
        if 0.30 <= u <= 0.65:
            px0 = max(0, int(cx - 0.02 * bw))
            px1 = min(w, int(cx + 0.95 * bw))
            out[:, px0:px1] = (45, 48, 55)
        return cv2.resize(out, out_size, interpolation=cv2.INTER_LINEAR)

    raise ValueError(f"Unknown video corruption scenario: {scenario!r}. Choose from {VIDEO_SCENARIOS}")


def _discover_motion_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    return sorted(input_path.rglob("motion.npz"))


def generate_corrupted_motion_dataset(
    input_path: Path,
    out_dir: Path,
    scenarios: Sequence[str] = MOTION_SCENARIOS,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate corrupted `.npz` clips + `manifest.json` from a motion file or directory."""
    motion_files = _discover_motion_files(input_path)
    if not motion_files:
        raise FileNotFoundError(f"No motion.npz files found under: {input_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    for idx, src in enumerate(motion_files):
        clip_name = src.parent.name if src.name == "motion.npz" else src.stem
        base_motion = load_human_motion(src)
        for s_idx, scenario in enumerate(scenarios):
            clip_seed = seed + idx * 1000 + s_idx * 17
            corrupted = apply_motion_corruption(base_motion, scenario, seed=clip_seed)
            corrupted.metadata["source_motion"] = str(src)
            clip_dir = out_dir / clip_name / scenario
            npz_path = save_human_motion(corrupted, clip_dir / "motion.npz")
            meta_path = clip_dir / "meta.json"
            record = {
                "clip": clip_name,
                "scenario": scenario,
                "seed": clip_seed,
                "fps": float(corrupted.fps),
                "num_frames": int(corrupted.root_transl.shape[0]),
                "source_motion": str(src),
                "motion_npz": str(npz_path),
            }
            meta_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            entries.append(record)

    manifest = {"kind": "corrupted_motions", "seed": int(seed), "scenarios": list(scenarios), "entries": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_corrupted_videos(
    video_path: Path,
    out_dir: Path,
    scenarios: Sequence[str] = VIDEO_SCENARIOS,
    *,
    bbox_norm: Tuple[float, float, float, float] = (0.25, 0.12, 0.75, 0.94),
) -> Dict[str, Any]:
    """Generate occluded/cropped RGB stress videos + `manifest.json` from a clean source video."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Video contains no readable frames: {video_path}")

    h, w = frames[0].shape[:2]
    bbox = (int(bbox_norm[0] * w), int(bbox_norm[1] * h), int(bbox_norm[2] * w), int(bbox_norm[3] * h))
    duration_s = max((len(frames) - 1) / max(fps, 1.0), 1e-3)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    for scenario in scenarios:
        out_mp4 = out_dir / f"{video_path.stem}_{scenario}.mp4"
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
        for i, frame in enumerate(frames):
            writer.write(transform_bgr_frame(frame, scenario, i / max(fps, 1.0), duration_s, bbox))
        writer.release()
        entries.append(
            {
                "clip": video_path.stem,
                "scenario": scenario,
                "fps": fps,
                "num_frames": len(frames),
                "source_video": str(video_path),
                "video_mp4": str(out_mp4),
            }
        )

    manifest = {"kind": "corrupted_videos", "scenarios": list(scenarios), "entries": entries}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic dirty/partial-body stress datasets.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=Path, help="Input motion.npz file or directory of motion.npz files.")
    src_group.add_argument("--video", type=Path, help="Input RGB video (.mp4) for crop/occluder synthesis.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated dataset.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Subset of scenarios to generate (defaults to all scenarios for the chosen input mode).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic RNG seed.")
    args = parser.parse_args()

    if args.input is not None:
        scenarios = args.scenarios or list(MOTION_SCENARIOS)
        manifest = generate_corrupted_motion_dataset(args.input, args.out_dir, scenarios, seed=args.seed)
        print(f"Generated {len(manifest['entries'])} corrupted motion clips -> {args.out_dir / 'manifest.json'}")
    else:
        scenarios = args.scenarios or list(VIDEO_SCENARIOS)
        manifest = generate_corrupted_videos(args.video, args.out_dir, scenarios)
        print(f"Generated {len(manifest['entries'])} corrupted RGB videos -> {args.out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
