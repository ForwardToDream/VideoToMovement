"""Unit tests for the vision stage (offline, no network or weights required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from video_to_movement.common.schemas import HumanMotionData
from video_to_movement.vision.config import load_vision_config
from video_to_movement.vision.io import load_human_motion, save_human_motion
from video_to_movement.vision.preprocess import pad_video_to_square, probe_video
from video_to_movement.vision.runner import extract_human_motion
from video_to_movement.vision.visualize import _draw_2d_panel


def test_historical_human_motion_npz_roundtrip(tmp_path):
    motion = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=np.zeros((10, 3), dtype=np.float32),
        global_orient=np.zeros((10, 3), dtype=np.float32),
        body_pose=np.zeros((10, 63), dtype=np.float32),
        betas=np.zeros((10,), dtype=np.float32),
        foot_contact=np.ones((10, 2), dtype=np.float32),
        keypoints_3d=np.zeros((10, 24, 3), dtype=np.float32),
        metadata={"backend": "rtmw3d", "coord_frame": "z_up"},
    )
    out = save_human_motion(motion, tmp_path / "motion.npz")
    loaded = load_human_motion(out)
    assert loaded.fps == 30.0
    assert loaded.model_type == "smpl"
    assert loaded.metadata["backend"] == "rtmw3d"
    assert np.allclose(loaded.foot_contact, 1.0)


@pytest.mark.parametrize("backend", ["rtmw3d", "gvhmr"])
def test_vision_config_rejects_alternative_inference_backends(tmp_path, backend):
    preset = tmp_path / "vision.yaml"
    preset.write_text(f"vision:\n  primary_backend: {backend}\n")
    with pytest.raises(ValueError, match="SAM3DBody-cpp"):
        load_vision_config(preset)


def test_sam3dbody_can_extract_without_exporting_bvh(tmp_path, monkeypatch):
    from video_to_movement.vision import runner

    source = tmp_path / "source.mp4"
    points = np.zeros((3, 24, 3), dtype=np.float32)
    seen_bvh = []

    def pad_video(video, destination, size):
        assert video == source
        assert size == (20, 32)
        destination.write_text("padded input")
        return destination

    def extract_bvh(self, video, bvh):
        assert video.read_text() == "padded input"
        bvh.write_text("temporary BVH")
        seen_bvh.append(bvh)

    def read_bvh(path, config):
        assert path.read_text() == "temporary BVH"
        return points, 30.0, points[:, 0]

    monkeypatch.setattr(runner, "probe_video", lambda _: SimpleNamespace(fps=30.0, width=20, height=32))
    monkeypatch.setattr(runner, "resample_video_to_fps", lambda src, *_args, **_kwargs: src)
    monkeypatch.setattr(runner, "pad_video_to_square", pad_video)
    monkeypatch.setattr(runner.SAM3DBodyBackend, "extract_bvh", extract_bvh)
    monkeypatch.setattr(runner, "lafan_bvh_to_smpl24_zup", read_bvh)
    out = tmp_path / "output"
    artifacts = {}
    motion = extract_human_motion(source, None, out, export_bvh=False, render_preview=False, artifacts=artifacts)
    assert motion.metadata["backend"] == "sam3dbody"
    assert motion.metadata["inference_padding"] == "black_square"
    assert motion.metadata["bvh_file"] is None
    assert (out / "motion.npz").is_file()
    assert artifacts == {"human_motion_npz": out / "motion.npz"}
    assert not seen_bvh[0].exists()
    assert not (out / "motion_lafan1.bvh").exists()


@pytest.mark.parametrize(
    ("height", "width", "left", "right", "top", "bottom"),
    [(192, 108, 164, 316, 0, 270), (108, 192, 0, 480, 0, 270), (100, 240, 0, 480, 35, 235)],
)
def test_preview_preserves_ratio_with_centered_black_padding(height, width, left, right, top, bottom):
    frame = np.full((height, width, 3), 100, dtype=np.uint8)
    panel = _draw_2d_panel(frame, None, 0, 30.0)
    assert panel.shape == (270, 480, 3)
    # The timestamp occupies the first few rows.
    expected = np.zeros_like(panel)
    expected[top:bottom, left:right] = 100
    np.testing.assert_array_equal(panel[35:], expected[35:])


@pytest.mark.parametrize(("width", "height"), [(64, 96), (96, 64)])
def test_inference_input_pads_full_frame_without_resizing(tmp_path, width, height):
    import cv2

    raw = tmp_path / "raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    frame = np.full((height, width, 3), 160, dtype=np.uint8)
    frame[:4] = (90, 190, 140)
    frame[:, :4] = (220, 100, 180)
    writer.write(frame)
    writer.release()
    padded = pad_video_to_square(raw, tmp_path / "square.mp4", (width, height))

    def decode(path):
        capture = cv2.VideoCapture(str(path))
        try:
            ok, image = capture.read()
            assert ok
            return image
        finally:
            capture.release()

    side = max(width, height)
    expected = np.zeros((side, side, 3), dtype=np.uint8)
    x, y = (side - width) // 2, (side - height) // 2
    expected[y : y + height, x : x + width] = decode(raw)
    np.testing.assert_array_equal(decode(padded), expected)


def test_probe_real_short_video_if_present():
    sample = Path("data/raw_videos/aistpp/ballet-jazz.mp4")
    if not sample.is_file():
        pytest.skip("Sample short video not present")
    meta = probe_video(sample)
    assert meta.width == 1920 and meta.height == 1080
    assert 59.0 < meta.fps < 61.0
    assert meta.duration_s > 10.0


def test_sam3dbody_lafan_bvh_parser_and_zup_alignment(tmp_path):
    from video_to_movement.vision.backends.sam3dbody import (
        lafan_bvh_to_smpl24_zup,
        parse_bvh_to_world_positions,
    )
    from video_to_movement.vision.config import PostprocessConfig
    from video_to_movement.vision.postprocess import estimate_smpl24_foot_contact

    # Minimal LAFAN1 BVH with Y-up (+X left, +Y up, +Z forward), offsets in cm
    bvh_text = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 95.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 10.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Spine1
    {
      OFFSET 0.0 12.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Spine2
      {
        OFFSET 0.0 15.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Neck
        {
          OFFSET 0.0 12.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT Head
          {
            OFFSET 0.0 14.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0.0 10.0 0.0
            }
          }
        }
        JOINT LeftShoulder
        {
          OFFSET 6.0 10.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftArm
          {
            OFFSET 12.0 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftForeArm
            {
              OFFSET 25.0 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT LeftHand
              {
                OFFSET 24.0 0.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT LeftHandMiddle1
                {
                  OFFSET 8.0 0.0 0.0
                  CHANNELS 3 Zrotation Xrotation Yrotation
                  End Site { OFFSET 5.0 0.0 0.0 }
                }
              }
            }
          }
        }
        JOINT RightShoulder
        {
          OFFSET -6.0 10.0 0.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightArm
          {
            OFFSET -12.0 0.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightForeArm
            {
              OFFSET -25.0 0.0 0.0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT RightHand
              {
                OFFSET -24.0 0.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT RightHandMiddle1
                {
                  OFFSET -8.0 0.0 0.0
                  CHANNELS 3 Zrotation Xrotation Yrotation
                  End Site { OFFSET -5.0 0.0 0.0 }
                }
              }
            }
          }
        }
      }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 9.0 -5.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0.0 -42.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftFoot
      {
        OFFSET 0.0 -42.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftToe
        {
          OFFSET 0.0 -6.0 14.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site { OFFSET 0.0 0.0 6.0 }
        }
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -9.0 -5.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 0.0 -42.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightFoot
      {
        OFFSET 0.0 -42.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightToe
        {
          OFFSET 0.0 -6.0 14.0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site { OFFSET 0.0 0.0 6.0 }
        }
      }
    }
  }
}
MOTION
Frames: 6
Frame Time: 0.0333333
""" + "\n".join(
        " ".join(["10.0 95.0 -200.0"] + ["0.0"] * (24 * 3)) for _ in range(6)
    ) + "\n"

    bvh_file = tmp_path / "syn_lafan.bvh"
    bvh_file.write_text(bvh_text, encoding="utf-8")

    fps, _, world_m = parse_bvh_to_world_positions(bvh_file)
    assert abs(fps - 30.0) < 0.05
    assert world_m.shape[0] == 6

    smpl24, out_fps, root_transl = lafan_bvh_to_smpl24_zup(bvh_file, PostprocessConfig())
    assert abs(out_fps - 30.0) < 0.05
    assert smpl24.shape == (6, 24, 3)
    # Center XY at frame 0, ground Z=0 at toes/ankles
    assert np.allclose(root_transl[0, :2], [0.0, 0.0], atol=1e-5)
    assert abs(float(smpl24[0, 10, 2])) < 1e-4  # left_foot at z=0
    assert smpl24[0, 15, 2] > smpl24[0, 0, 2] > smpl24[0, 10, 2]  # head > pelvis > foot
    assert smpl24[0, 16, 1] > smpl24[0, 17, 1]  # left_shoulder +Y > right_shoulder -Y
    assert smpl24[0, 10, 0] > smpl24[0, 7, 0]   # left_toe +X forward of left_ankle

    fc = estimate_smpl24_foot_contact(smpl24, fps=out_fps)
    assert fc.shape == (6, 2)
    assert np.all(fc > 0.5)  # stationary feet are planted

    # Verify real CPU repostprocess_cached_bvh produces a valid Layer-2 motion.npz with version stamp
    from video_to_movement.vision import (
        VISION_POSTPROCESS_VERSION,
        VisionConfig,
        is_postprocess_current,
        postprocess_lafan_bvh,
        repostprocess_cached_bvh,
        save_vision_cache_entry,
    )

    entry = tmp_path / "cache_entry"
    entry.mkdir()
    (entry / "motion_lafan1.bvh").write_text(bvh_text, encoding="utf-8")
    dummy_vid = tmp_path / "dummy.mp4"
    dummy_vid.write_bytes(b"fake")
    raw = entry / "motion_lafan1.bvh"
    original = postprocess_lafan_bvh(raw, VisionConfig(target_fps=60.0))
    save_vision_cache_entry(entry, dummy_vid, original, bvh_path=raw)
    refreshed = repostprocess_cached_bvh(entry, dummy_vid, config_path=None, render_preview=False)
    assert refreshed.metadata["inference_fingerprint"] == original.metadata["inference_fingerprint"]
    assert refreshed.metadata["postprocess_version"] == VISION_POSTPROCESS_VERSION
    assert is_postprocess_current(refreshed)
    assert (entry / "motion.npz").is_file()
    assert (entry / "meta.json").is_file()


def test_stabilize_smpl24_suppresses_depth_shake_and_preserves_arm_wave():
    from video_to_movement.vision.config import FootContactConfig, PostprocessConfig
    from video_to_movement.vision.postprocess import stabilize_smpl24_zup

    t_len = 90
    fps = 30.0
    t = np.arange(t_len, dtype=np.float32) / fps
    pts = np.zeros((t_len, 24, 3), dtype=np.float32)
    pts[:, :, 2] = 0.9
    pts[:, 1, 1] = 0.1
    pts[:, 2, 1] = -0.1
    pts[:, 7, :] = [0.0, 0.1, 0.04]
    pts[:, 10, :] = [0.12, 0.1, 0.0]
    pts[:, 8, :] = [0.0, -0.1, 0.04]
    pts[:, 11, :] = [0.12, -0.1, 0.0]

    # Inject 4 Hz monocular depth X shake (40mm) onto whole body, plus slow 0.8 Hz left wrist wave
    depth_shake = 0.04 * np.sin(2.0 * np.pi * 4.0 * t)
    pts[:, :, 0] += depth_shake[:, None]
    arm_wave = 0.35 * np.sin(2.0 * np.pi * 0.8 * t)
    pts[:, 20, 2] = 1.1 + arm_wave

    stab, fc, root = stabilize_smpl24_zup(
        pts, fps=fps, post_cfg=PostprocessConfig(), fc_cfg=FootContactConfig()
    )
    assert stab.shape == (t_len, 24, 3)
    assert fc.shape == (t_len, 2)
    assert np.std(root[:, 0]) < 0.008  # >5x reduction of 4 Hz depth shake
    assert np.std(stab[:, 20, 2] - stab[:, 0, 2]) > 0.22  # 0.8 Hz arm wave preserved


def test_flight_clearance_separates_jumps_flips_from_single_leg_and_tilt_drift():
    """Detect true jumps/backflips while keeping single-leg kicks and drifted stance grounded."""
    from video_to_movement.common.grounding import estimate_smpl24_flight_clearance
    from video_to_movement.vision.postprocess import estimate_smpl24_foot_contact

    fps = 30.0
    t_len = 90
    t = np.arange(t_len, dtype=np.float64) / fps
    base = np.zeros((t_len, 24, 3), dtype=np.float64)
    base[:, 0, 2] = 0.90
    base[:, 16, 2] = 1.40
    base[:, 17, 2] = 1.40
    base[:, [7, 8, 10, 11], 2] = 0.02

    # 1) 0.35 m ballistic vertical jump (v0 = 2.62 m/s, free-fall ~0.534 s)
    kp_jump = base.copy()
    for k in range(t_len):
        if 1.0 <= t[k] <= 1.534:
            tau = t[k] - 1.0
            h = max(0.0, 2.62 * tau - 0.5 * 9.81 * tau * tau)
            kp_jump[k, :, 2] += h
    c_jump, a_jump, _ = estimate_smpl24_flight_clearance(kp_jump, fps)
    assert int(np.sum(a_jump)) >= 12
    assert 0.30 <= float(np.max(c_jump)) <= 0.36
    assert float(c_jump[0]) == 0.0 and float(c_jump[-1]) == 0.0

    # 2) 0.50 m backflip with torso inversion at apex
    kp_flip = base.copy()
    for k in range(t_len):
        if 1.0 <= t[k] <= 1.64:
            tau = (t[k] - 1.0) / 0.64
            kp_flip[k, :, 2] += 0.50 * np.sin(np.pi * tau)
            ang = 2.0 * np.pi * tau
            kp_flip[k, 16, 2] = kp_flip[k, 0, 2] + 0.50 * np.cos(ang)
            kp_flip[k, 17, 2] = kp_flip[k, 0, 2] + 0.50 * np.cos(ang)
    c_flip, a_flip, _ = estimate_smpl24_flight_clearance(kp_flip, fps)
    assert int(np.sum(a_flip)) >= 14
    assert float(np.max(c_flip)) > 0.44

    # 3) 0.45 m single-leg high kick (left foot stays planted on ground)
    kp_kick = base.copy()
    for k in range(t_len):
        if 1.0 <= t[k] <= 1.8:
            kp_kick[k, [8, 11], 2] += 0.45 * np.sin(np.pi * (t[k] - 1.0) / 0.8)
    c_kick, a_kick, _ = estimate_smpl24_flight_clearance(kp_kick, fps)
    assert int(np.sum(a_kick)) == 0
    assert float(np.max(c_kick)) == 0.0

    # 4) Grounded standing with >40 mm monocular pitch-induced Z drift along slow depth shift
    t_long = np.arange(180, dtype=np.float64) / fps
    kp_drift = np.repeat(base[:1], 180, axis=0)
    x_drift = np.linspace(-0.35, 0.35, 180)
    kp_drift[:, :, 0] = x_drift[:, None]
    kp_drift[:, :, 2] += 0.06 * x_drift[:, None]  # ~3.4 deg slope -> 42 mm Z drift
    c_drift, a_drift, _ = estimate_smpl24_flight_clearance(kp_drift, fps)
    fc_drift = estimate_smpl24_foot_contact(kp_drift, fps)
    assert int(np.sum(a_drift)) == 0
    assert float(np.max(c_drift)) == 0.0
    assert float(np.mean(fc_drift > 0.5)) > 0.90

    # 5) Slow 0.65 s grounded knee-bounce / heel-raise (55 mm height, incompatible with ballistic flight)
    kp_bounce = base.copy()
    for k in range(t_len):
        if 1.0 <= t[k] <= 1.65:
            kp_bounce[k, :, 2] += 0.055 * np.sin(np.pi * (t[k] - 1.0) / 0.65)
    c_bounce, a_bounce, _ = estimate_smpl24_flight_clearance(kp_bounce, fps)
    assert int(np.sum(a_bounce)) == 0
    assert float(np.max(c_bounce)) == 0.0


def test_vision_store_roundtrip_sha_invalidation_and_batch(tmp_path, monkeypatch):
    """Verify vision cache layout, SHA-256 invalidation, discovery, and batch skipping."""
    from video_to_movement.vision import (
        discover_videos,
        discover_vision_motions,
        extract_vision_batch,
        load_cached_vision_motion,
        runner,
        save_vision_cache_entry,
        vision_entry_dir,
    )

    raw_dir = tmp_path / "raw_videos"
    store_dir = tmp_path / "vision_motions"
    short_dir = raw_dir / "short"
    short_dir.mkdir(parents=True)
    vid_a = short_dir / "pop-short.mp4"
    vid_b = short_dir / "lock-short.mp4"
    vid_ext = tmp_path / "outside.mp4"
    vid_a.write_bytes(b"pop-bytes-v1")
    vid_b.write_bytes(b"lock-bytes-v1")
    vid_ext.write_bytes(b"ext-bytes")

    mirrored = vision_entry_dir(vid_a, backend="sam3dbody", store_root=store_dir, raw_videos_root=raw_dir)
    assert mirrored == store_dir / "sam3dbody" / "short" / "pop-short"
    ext_dir = vision_entry_dir(vid_ext, backend="gvhmr", store_root=store_dir, raw_videos_root=raw_dir)
    assert ext_dir.parent == store_dir / "gvhmr" / "custom"

    motion = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=np.zeros((5, 3), dtype=np.float32),
        global_orient=np.zeros((5, 3), dtype=np.float32),
        body_pose=np.zeros((5, 63), dtype=np.float32),
        foot_contact=np.ones((5, 2), dtype=np.float32),
        keypoints_3d=np.zeros((5, 24, 3), dtype=np.float32),
        metadata={"backend": "sam3dbody"},
    )
    save_vision_cache_entry(mirrored, vid_a, motion, backend="sam3dbody")
    hit = load_cached_vision_motion(vid_a, backend="sam3dbody", store_root=store_dir, raw_videos_root=raw_dir)
    assert hit is not None and hit[1] == mirrored

    # Modifying source video invalidates SHA-256 cache hit
    vid_a.write_bytes(b"pop-bytes-v2-modified")
    assert load_cached_vision_motion(vid_a, backend="sam3dbody", store_root=store_dir, raw_videos_root=raw_dir) is None

    # Save another backend entry to verify backend filtering
    save_vision_cache_entry(ext_dir, vid_ext, HumanMotionData(**{**motion.__dict__, "metadata": {"backend": "gvhmr"}}), backend="gvhmr")
    assert len(discover_videos(short_dir)) == 2
    assert len(discover_vision_motions(store_dir)) == 2
    assert discover_vision_motions(store_dir, backend="gvhmr") == [ext_dir / "motion.npz"]

    # Historical entries remain readable, while raw-video runs refresh obsolete preprocessing or postprocess.
    from video_to_movement.vision import (
        VISION_POSTPROCESS_VERSION,
        load_cached_vision_bvh,
        load_vision_config,
        vision_inference_fingerprint,
        vision_inference_params,
        vision_postprocess_fingerprint,
    )

    default_vcfg = load_vision_config("config/robots/roban_s17/vision.yaml")
    save_vision_cache_entry(mirrored, vid_a, motion, backend="sam3dbody")
    assert load_cached_vision_motion(
        vid_a, store_root=store_dir, raw_videos_root=raw_dir, require_current_preprocessing=True
    ) is None
    motion.metadata.update(
        inference_padding="black_square",
        inference_params=vision_inference_params(default_vcfg),
        inference_fingerprint=vision_inference_fingerprint(default_vcfg),
    )
    save_vision_cache_entry(mirrored, vid_a, motion, backend="sam3dbody")
    # Missing postprocess_version must invalidate Layer-2 cache
    assert load_cached_vision_motion(
        vid_a,
        store_root=store_dir,
        raw_videos_root=raw_dir,
        require_current_preprocessing=True,
        require_current_postprocess=True,
        vision_config=default_vcfg,
    ) is None

    # Adding a cached Layer-1 BVH enables CPU repostprocessing without rerunning GPU extraction
    bvh_stub = mirrored / "motion_lafan1.bvh"
    bvh_stub.write_text("cached-bvh", encoding="utf-8")
    save_vision_cache_entry(mirrored, vid_a, motion, bvh_path=bvh_stub, backend="sam3dbody")
    assert load_cached_vision_bvh(
        vid_a, store_root=store_dir, raw_videos_root=raw_dir, require_current_preprocessing=True
    ) == (bvh_stub, mirrored)

    reproc_calls = []

    def fake_repostprocess(entry_dir, video_path, config_path=None, *, render_preview=False):
        reproc_calls.append(Path(video_path).name)
        fresh = HumanMotionData(
            **{
                **motion.__dict__,
                "metadata": {
                    **motion.metadata,
                    "postprocess_version": VISION_POSTPROCESS_VERSION,
                    "postprocess_fingerprint": vision_postprocess_fingerprint(default_vcfg),
                },
            }
        )
        save_vision_cache_entry(entry_dir, video_path, fresh, bvh_path=entry_dir / "motion_lafan1.bvh", backend="sam3dbody")
        return fresh

    calls = []

    def fake_extract(video_path, config_path=None, output_dir=None, export_bvh=True, render_preview=True, render_video=False, *, artifacts=None):
        calls.append(Path(video_path).name)
        fresh = HumanMotionData(
            **{
                **motion.__dict__,
                "metadata": {
                    **motion.metadata,
                    "postprocess_version": VISION_POSTPROCESS_VERSION,
                    "postprocess_fingerprint": vision_postprocess_fingerprint(default_vcfg),
                },
            }
        )
        save_vision_cache_entry(output_dir, video_path, fresh, backend="sam3dbody")
        if artifacts is not None:
            artifacts["human_motion_npz"] = Path(output_dir) / "motion.npz"
        return fresh

    monkeypatch.setattr(runner, "repostprocess_cached_bvh", fake_repostprocess)
    monkeypatch.setattr(runner, "extract_human_motion", fake_extract)
    res1 = extract_vision_batch(short_dir, store_root=store_dir, raw_videos_root=raw_dir)
    assert [r["status"] for r in res1] == ["extracted", "repostprocessed"]
    assert calls == ["lock-short.mp4"]
    assert reproc_calls == ["pop-short.mp4"]

    # Second run hits Layer-2 cache for both without GPU extraction or repostprocessing
    res_hit = extract_vision_batch(short_dir, store_root=store_dir, raw_videos_root=raw_dir)
    assert [r["status"] for r in res_hit] == ["cached", "cached"]

    res2 = extract_vision_batch(short_dir, store_root=store_dir, raw_videos_root=raw_dir, force=True)
    assert [r["status"] for r in res2] == ["extracted", "extracted"]
    assert calls == ["lock-short.mp4", "lock-short.mp4", "pop-short.mp4"]


def test_smpl24_orientations_preserve_ankle_pitch_and_yaw():
    from video_to_movement.vision.skeleton import compute_smpl24_orientations

    # Neutral standing pose in Z-up (+X forward, +Y left, +Z up)
    pts = np.zeros((3, 24, 3), dtype=np.float64)
    pts[:, 0] = [0.0, 0.0, 0.90]   # pelvis
    pts[:, 3] = [0.0, 0.0, 1.00]   # spine1
    pts[:, 9] = [0.0, 0.0, 1.30]   # spine3
    pts[:, 12] = [0.0, 0.0, 1.45]  # neck
    pts[:, 16] = [0.0, 0.20, 1.40] # left_shoulder
    pts[:, 17] = [0.0, -0.20, 1.40]# right_shoulder
    pts[:, 1] = [0.0, 0.10, 0.85]  # left_hip
    pts[:, 4] = [0.0, 0.10, 0.45]  # left_knee
    pts[:, 7] = [0.0, 0.10, 0.05]  # left_ankle
    pts[:, 2] = [0.0, -0.10, 0.85] # right_hip
    pts[:, 5] = [0.0, -0.10, 0.45] # right_knee
    pts[:, 8] = [0.0, -0.10, 0.05] # right_ankle

    # Frame 0: flat horizontal feet (+X)
    pts[0, 10] = [0.15, 0.10, 0.05]
    pts[0, 11] = [0.15, -0.10, 0.05]
    # Frame 1: shin stationary, toes pitched UP by 30 deg
    th = np.deg2rad(30.0)
    pts[1, 10] = [0.15 * np.cos(th), 0.10, 0.05 + 0.15 * np.sin(th)]
    pts[1, 11] = [0.15 * np.cos(th), -0.10, 0.05 + 0.15 * np.sin(th)]
    # Frame 2: shin stationary, left toe yawed +25 deg
    yaw = np.deg2rad(25.0)
    pts[2, 10] = [0.15 * np.cos(yaw), 0.10 + 0.15 * np.sin(yaw), 0.05]
    pts[2, 11] = [0.15, -0.10, 0.05]

    _, body_pose = compute_smpl24_orientations(pts)
    left_ankle_rv = body_pose[:, 18:21]   # joint 7 (index 7-1 = 6 -> 18:21)
    right_ankle_rv = body_pose[:, 21:24]  # joint 8 (index 8-1 = 7 -> 21:24)

    assert np.rad2deg(np.linalg.norm(left_ankle_rv[0])) == pytest.approx(0.0, abs=1e-4)
    assert np.rad2deg(np.linalg.norm(left_ankle_rv[1])) == pytest.approx(30.0, abs=1e-3)
    assert np.rad2deg(np.linalg.norm(right_ankle_rv[1])) == pytest.approx(30.0, abs=1e-3)
    assert np.rad2deg(left_ankle_rv[1, 1]) == pytest.approx(-30.0, abs=1e-3)
    assert np.rad2deg(np.linalg.norm(left_ankle_rv[2])) == pytest.approx(25.0, abs=1e-3)
    assert np.rad2deg(left_ankle_rv[2, 2]) == pytest.approx(25.0, abs=1e-3)


def test_vision_layer1_bvh_cache_invalidates_on_inference_config_changes_and_preserves_provenance(
    tmp_path,
):
    from dataclasses import replace
    from video_to_movement.vision import (
        VISION_POSTPROCESS_VERSION,
        VisionConfig,
        load_cached_vision_bvh,
        load_cached_vision_motion,
        repostprocess_cached_bvh,
        save_vision_cache_entry,
        vision_entry_dir,
        vision_inference_fingerprint,
        vision_inference_params,
        vision_postprocess_fingerprint,
    )

    raw_dir = tmp_path / "raw_videos"
    store_dir = tmp_path / "vision_motions"
    raw_dir.mkdir()
    vid = raw_dir / "dance.mp4"
    vid.write_bytes(b"video-bytes")
    entry = vision_entry_dir(vid, store_root=store_dir, raw_videos_root=raw_dir)
    entry.mkdir(parents=True)
    bvh = entry / "motion_lafan1.bvh"
    bvh.write_text("dummy-bvh", encoding="utf-8")

    cfg_30 = VisionConfig()
    cfg_30.sam3dbody.onnx_dir = str(tmp_path)
    weights = tmp_path / (cfg_30.sam3dbody.backbone_name + ".data")
    weights.write_bytes(b"weights-A")
    motion = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=np.zeros((4, 3), dtype=np.float32),
        global_orient=np.zeros((4, 3), dtype=np.float32),
        body_pose=np.zeros((4, 63), dtype=np.float32),
        foot_contact=np.ones((4, 2), dtype=np.float32),
        keypoints_3d=np.zeros((4, 24, 3), dtype=np.float32),
        metadata={
            "backend": "sam3dbody",
            "inference_padding": "black_square",
            "inference_params": vision_inference_params(cfg_30),
            "inference_fingerprint": vision_inference_fingerprint(cfg_30),
            "postprocess_version": VISION_POSTPROCESS_VERSION,
            "postprocess_fingerprint": vision_postprocess_fingerprint(cfg_30),
        },
    )
    save_vision_cache_entry(entry, vid, motion, bvh_path=bvh, backend="sam3dbody")

    # Exact config hits both Layer 1 and Layer 2
    assert load_cached_vision_bvh(
        vid, store_root=store_dir, raw_videos_root=raw_dir, vision_config=cfg_30
    ) == (bvh, entry)
    assert load_cached_vision_motion(
        vid,
        store_root=store_dir,
        raw_videos_root=raw_dir,
        require_current_preprocessing=True,
        require_current_postprocess=True,
        vision_config=cfg_30,
    ) is not None

    # 1) 30 FPS -> 60 FPS must miss BOTH Layer-1 BVH and Layer-2 NPZ
    cfg_60 = replace(cfg_30, target_fps=60.0)
    assert load_cached_vision_bvh(
        vid, store_root=store_dir, raw_videos_root=raw_dir, vision_config=cfg_60
    ) is None
    assert load_cached_vision_motion(
        vid,
        store_root=store_dir,
        raw_videos_root=raw_dir,
        require_current_preprocessing=True,
        require_current_postprocess=True,
        vision_config=cfg_60,
    ) is None

    # 2) refined_pose True -> False must miss BOTH Layer-1 BVH and Layer-2 NPZ
    cfg_no_refine = replace(cfg_30, sam3dbody=replace(cfg_30.sam3dbody, refined_pose=False))
    assert load_cached_vision_bvh(
        vid, store_root=store_dir, raw_videos_root=raw_dir, vision_config=cfg_no_refine
    ) is None

    # 3) Postprocess-only change misses Layer 2 while STILL hitting Layer 1 BVH
    cfg_post = replace(cfg_30, postprocess=replace(cfg_30.postprocess, depth_cutoff_hz=2.4))
    assert load_cached_vision_motion(
        vid,
        store_root=store_dir,
        raw_videos_root=raw_dir,
        require_current_preprocessing=True,
        require_current_postprocess=True,
        vision_config=cfg_post,
    ) is None
    assert load_cached_vision_bvh(
        vid, store_root=store_dir, raw_videos_root=raw_dir, vision_config=cfg_post
    ) == (bvh, entry)

    # Same filename and size, different external ONNX weights.
    lookup = {"store_root": store_dir, "raw_videos_root": raw_dir, "vision_config": cfg_30}
    weights.write_bytes(b"weights-B")
    assert load_cached_vision_bvh(vid, **lookup) is None
    assert load_cached_vision_motion(vid, **lookup, require_current_preprocessing=True) is None
    weights.write_bytes(b"weights-A")
    assert load_cached_vision_bvh(vid, **lookup) == (bvh, entry)

    # A swapped BVH must never be promoted to a trusted NPZ by the fallback path.
    before = (entry / "meta.json").read_bytes()
    bvh.write_text("another dance")
    assert load_cached_vision_motion(vid, **lookup, require_current_postprocess=True) is None
    assert load_cached_vision_bvh(vid, **lookup) is None
    with pytest.raises(ValueError, match="SHA-256"):
        repostprocess_cached_bvh(entry, vid, config_path=None)
    assert (entry / "meta.json").read_bytes() == before
