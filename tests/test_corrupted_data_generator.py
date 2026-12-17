"""Unit tests for ``scripts/data/generate_corrupted_motions.py``."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from video_to_movement.common import HumanMotionData, load_human_motion, save_human_motion

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts/data/generate_corrupted_motions.py"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("generate_corrupted_motions", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_clean_motion(n_frames: int = 90, fps: float = 30.0) -> HumanMotionData:
    k3 = np.zeros((n_frames, 24, 3), dtype=np.float32)
    t = np.arange(n_frames, dtype=np.float32) / fps
    k3[:, 0] = np.column_stack([0.05 * np.sin(t), np.zeros(n_frames), np.full(n_frames, 0.92)])
    k3[:, 1] = k3[:, 0] + [0.0, 0.10, -0.02]
    k3[:, 2] = k3[:, 0] + [0.0, -0.10, -0.02]
    k3[:, 4] = k3[:, 0] + [0.02, 0.10, -0.44]
    k3[:, 5] = k3[:, 0] + [0.02, -0.10, -0.44]
    k3[:, 7] = k3[:, 0] + [0.0, 0.10, -0.85]
    k3[:, 8] = k3[:, 0] + [0.0, -0.10, -0.85]
    k3[:, 10] = k3[:, 7] + [0.14, 0.0, -0.04]
    k3[:, 11] = k3[:, 8] + [0.14, 0.0, -0.04]
    k3[:, 16] = k3[:, 0] + [0.0, 0.18, 0.50]
    k3[:, 17] = k3[:, 0] + [0.0, -0.18, 0.50]
    k3[:, 18] = k3[:, 16] + [0.0, 0.05, -0.28]
    k3[:, 19] = k3[:, 17] + [0.0, -0.05, -0.28]
    k3[:, 20] = k3[:, 18] + [0.10, 0.0, -0.24]
    k3[:, 21] = k3[:, 19] + [0.10, 0.0, -0.24]
    return HumanMotionData(
        fps=fps,
        model_type="smpl",
        root_transl=k3[:, 0, :].copy(),
        global_orient=np.zeros((n_frames, 3), dtype=np.float32),
        body_pose=np.zeros((n_frames, 21, 3), dtype=np.float32),
        keypoints_3d=k3,
        foot_contact=np.ones((n_frames, 2), dtype=np.float32),
    )


def test_corrupted_motion_generator_deterministic_and_roundtrip(tmp_path):
    mod = _load_generator_module()
    src_npz = save_human_motion(_make_clean_motion(), tmp_path / "clean_clip" / "motion.npz")

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    man_a = mod.generate_corrupted_motion_dataset(src_npz, out_a, seed=7)
    man_b = mod.generate_corrupted_motion_dataset(src_npz, out_b, seed=7)

    assert len(man_a["entries"]) == len(mod.MOTION_SCENARIOS)
    assert (out_a / "manifest.json").is_file()
    manifest_disk = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest_disk["entries"]) == len(mod.MOTION_SCENARIOS)

    clean = load_human_motion(src_npz)
    for ea, eb in zip(man_a["entries"], man_b["entries"]):
        ma = load_human_motion(ea["motion_npz"])
        mb = load_human_motion(eb["motion_npz"])
        assert ma.metadata["synthetic_corrupted"] is True
        assert ma.metadata["corruption_scenario"] == ea["scenario"]
        # Deterministic across runs with identical seed
        np.testing.assert_array_equal(ma.keypoints_3d, mb.keypoints_3d)
        # Actually modifies the clean trajectory
        assert float(np.max(np.abs(ma.keypoints_3d - clean.keypoints_3d))) > 1e-3
        if ea["scenario"] == "low_fps_stutter":
            diffs = np.linalg.norm(np.diff(ma.keypoints_3d[:, 0, :], axis=0), axis=1)
            assert int(np.sum(diffs < 1e-7)) >= 30


def test_corrupted_video_frame_transforms_valid_shapes():
    mod = _load_generator_module()
    bgr = np.full((480, 640, 3), 128, dtype=np.uint8)
    bbox = (160, 60, 480, 450)
    for scenario in mod.VIDEO_SCENARIOS:
        out = mod.transform_bgr_frame(bgr, scenario, t_s=5.0, duration_s=10.0, bbox=bbox, out_size=(320, 240))
        assert out.shape == (240, 320, 3) and out.dtype == np.uint8
