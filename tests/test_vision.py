"""Unit tests for the vision stage (offline, no network or weights required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from video_to_movement.common.schemas import HumanMotionData
from video_to_movement.vision.backends.gvhmr import gvhmr_dict_to_human_motion
from video_to_movement.vision.config import load_vision_config
from video_to_movement.vision.io import load_human_motion, save_human_motion
from video_to_movement.vision.postprocess import (
    align_inplace_ground_and_root,
    estimate_foot_contact,
)
from video_to_movement.vision.preprocess import probe_video
from video_to_movement.vision.skeleton import (
    coco133_to_smpl24,
    compute_smpl24_orientations,
    export_lafan1_bvh,
    unproject_rtmw3d_to_zup,
)


def _make_synthetic_coco133(t_len: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic standing/stepping COCO-133 sequence in pixel+z_rel space."""
    w, h = 1920, 1080
    k2 = np.zeros((t_len, 133, 2), dtype=np.float32)
    z_rel = np.zeros((t_len, 133), dtype=np.float32)

    # Pixel positions for upright dancer centered at (960, 660)
    base_2d = {
        0: (960.0, 480.0),   # nose
        3: (980.0, 475.0),   # l_ear
        4: (940.0, 475.0),   # r_ear
        5: (1015.0, 520.0),  # l_shoulder
        6: (905.0, 520.0),   # r_shoulder
        7: (1035.0, 600.0),  # l_elbow
        8: (885.0, 600.0),   # r_elbow
        9: (1045.0, 670.0),  # l_wrist
        10: (875.0, 670.0),  # r_wrist
        11: (990.0, 660.0),  # l_hip
        12: (930.0, 660.0),  # r_hip
        13: (995.0, 750.0),  # l_knee
        14: (925.0, 750.0),  # r_knee
        15: (995.0, 840.0),  # l_ankle
        16: (925.0, 840.0),  # r_ankle
        17: (995.0, 855.0),  # l_big_toe
        18: (1005.0, 855.0), # l_small_toe
        19: (995.0, 850.0),  # l_heel
        20: (925.0, 855.0),  # r_big_toe
        21: (915.0, 855.0),  # r_small_toe
        22: (925.0, 850.0),  # r_heel
    }
    for idx, (u, v) in base_2d.items():
        k2[:, idx, 0] = u
        k2[:, idx, 1] = v
    z_rel[:, [17, 18, 20, 21]] = -0.18  # toes forward toward camera

    # Lift left foot during middle third of clip
    lift = np.zeros(t_len, dtype=np.float32)
    lift[10:20] = -45.0  # pixel up (-v)
    for idx in (15, 17, 18, 19):
        k2[:, idx, 1] += lift

    return k2, z_rel


def test_human_motion_npz_roundtrip(tmp_path):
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


def test_unproject_smpl24_ground_contact_and_bvh(tmp_path):
    cfg = load_vision_config("config/robots/roban_s17/vision.yaml")
    k2, z_rel = _make_synthetic_coco133(t_len=30)
    kpts_zup = unproject_rtmw3d_to_zup(k2, z_rel, (1920, 1080))

    # Verify canonical Z-up axes: +Z up (nose > ankle), +Y left (l_sh > r_sh), +X fwd (toe > heel)
    assert np.all(kpts_zup[:, 0, 2] > kpts_zup[:, 16, 2])
    assert np.all(kpts_zup[:, 5, 1] > kpts_zup[:, 6, 1])
    assert np.all(kpts_zup[:, 17, 0] > kpts_zup[:, 19, 0])

    aligned, root_transl = align_inplace_ground_and_root(kpts_zup, cfg.postprocess, fps=30.0)
    assert aligned[:, 16, 2].min() >= -0.05  # right foot near z=0

    contacts = estimate_foot_contact(aligned, fps=30.0, cfg=cfg.foot_contact)
    assert contacts.shape == (30, 2)
    # Right foot stays planted; left foot lifts during frames 10..20
    assert contacts[:, 1].mean() > 0.8
    assert contacts[13:17, 0].mean() < 0.2

    smpl24 = coco133_to_smpl24(aligned)
    assert smpl24.shape == (30, 24, 3)
    global_orient, body_pose = compute_smpl24_orientations(smpl24)
    assert global_orient.shape == (30, 3)
    assert body_pose.shape == (30, 63)
    assert np.all(np.isfinite(global_orient)) and np.all(np.isfinite(body_pose))

    bvh_path = export_lafan1_bvh(
        smpl24, global_orient, body_pose, root_transl, fps=30.0, output_path=tmp_path / "test.bvh"
    )
    text = bvh_path.read_text(encoding="utf-8")
    assert "ROOT Hips" in text
    assert "Frames: 30" in text
    assert "Frame Time: 0.033333" in text


def test_camera_pitch_alignment_straightens_upright_pose():
    cfg = load_vision_config("config/robots/roban_s17/vision.yaml")
    k2, z_rel = _make_synthetic_coco133(t_len=20)
    kpts_zup = unproject_rtmw3d_to_zup(k2, z_rel, (1920, 1080))
    # Inject a 12-deg downward camera pitch (positive +X lean on upper body)
    p = np.deg2rad(12.0)
    c, s = np.cos(p), np.sin(p)
    pitched = kpts_zup.copy()
    pitched[..., 0] = c * kpts_zup[..., 0] + s * kpts_zup[..., 2]
    pitched[..., 2] = -s * kpts_zup[..., 0] + c * kpts_zup[..., 2]

    aligned, _ = align_inplace_ground_and_root(pitched, cfg.postprocess, fps=30.0)
    mid_sh = 0.5 * (aligned[:, 5] + aligned[:, 6])
    mid_ank = 0.5 * (aligned[:, 15] + aligned[:, 16])
    assert abs(float(np.median(mid_sh[:, 0] - mid_ank[:, 0]))) < 0.02


def test_gvhmr_dict_adapter():
    t_len = 8
    pred = {
        "smpl_params_global": {
            "body_pose": np.zeros((t_len, 63), dtype=np.float32),
            "global_orient": np.zeros((t_len, 3), dtype=np.float32),
            "transl": np.array([[0.1, 1.0, 0.2]] * t_len, dtype=np.float32),
            "betas": np.zeros((1, 10), dtype=np.float32),
        }
    }
    motion = gvhmr_dict_to_human_motion(pred, fps=30.0, source_video="dummy.mp4")
    assert motion.model_type == "smplx"
    assert motion.betas.shape == (16,)
    # Y-up (0.1, 1.0, 0.2) -> Z-up (0.1, -0.2, 1.0)
    assert np.allclose(motion.root_transl[0], [0.1, -0.2, 1.0], atol=1e-5)


def test_probe_real_short_video_if_present():
    sample = Path("data/raw_videos/short/pop_gPO_sBM_c01_d10_mPO0_ch01.mp4")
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
