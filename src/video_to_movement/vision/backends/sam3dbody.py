"""SAM3DBody-cpp offline C++ backend & LAFAN1 BVH -> Z-up SMPL-24 adapter."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from ..config import PostprocessConfig, SAM3DBodyConfig
from ..skeleton import SMPL_24_JOINT_NAMES

# Mapping from canonical SMPL-24 joint names to SAM3DBody-cpp lafan.bvh joint names.
SMPL24_TO_LAFAN_BVH: Dict[str, Tuple[str, ...]] = {
    "pelvis": ("Hips",),
    "left_hip": ("LeftUpLeg",),
    "right_hip": ("RightUpLeg",),
    "spine1": ("Spine",),
    "left_knee": ("LeftLeg",),
    "right_knee": ("RightLeg",),
    "spine2": ("Spine1",),
    "left_ankle": ("LeftFoot",),
    "right_ankle": ("RightFoot",),
    "spine3": ("Spine2",),
    "left_foot": ("LeftToe",),
    "right_foot": ("RightToe",),
    "neck": ("Neck",),
    "left_collar": ("LeftShoulder",),
    "right_collar": ("RightShoulder",),
    "head": ("Head",),
    "left_shoulder": ("LeftArm",),
    "right_shoulder": ("RightArm",),
    "left_elbow": ("LeftForeArm",),
    "right_elbow": ("RightForeArm",),
    "left_wrist": ("LeftHand",),
    "right_wrist": ("RightHand",),
    "left_hand": ("LeftHandMiddle1", "LeftHand"),
    "right_hand": ("RightHandMiddle1", "RightHand"),
}


def parse_bvh_to_world_positions(
    bvh_path: str | Path,
    scale_to_m: float = 0.01,
) -> Tuple[float, List[str], np.ndarray]:
    """Parse a BVH file and compute world joint positions (T, J, 3) in metres."""
    path = Path(bvh_path)
    if not path.is_file():
        raise FileNotFoundError(f"BVH file not found: {path}")

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    joints: List[Tuple[int, str, int]] = []
    offsets: List[List[float]] = []
    channels: Dict[int, List[str]] = {}
    stack: List[int] = []

    idx = 0
    n_lines = len(lines)
    hier_tokens: List[str] = []
    while idx < n_lines:
        s = lines[idx].strip()
        idx += 1
        if s == "MOTION":
            break
        s = s.replace("{", " { ").replace("}", " } ")
        hier_tokens.extend(s.split())

    ti = 0
    nt = len(hier_tokens)
    while ti < nt:
        head = hier_tokens[ti]
        if head in ("ROOT", "JOINT") and ti + 1 < nt:
            parent = stack[-1] if stack else -1
            joints.append((len(joints), hier_tokens[ti + 1], parent))
            ti += 2
        elif head == "End" and ti + 1 < nt and hier_tokens[ti + 1] == "Site":
            parent = stack[-1]
            joints.append((len(joints), f"End_{joints[parent][1]}", parent))
            ti += 2
        elif head == "{":
            stack.append(len(joints) - 1)
            ti += 1
        elif head == "}":
            stack.pop()
            ti += 1
        elif head == "OFFSET" and ti + 3 < nt:
            offsets.append(
                [float(hier_tokens[ti + 1]), float(hier_tokens[ti + 2]), float(hier_tokens[ti + 3])]
            )
            ti += 4
        elif head == "CHANNELS" and ti + 1 < nt:
            n_ch = int(hier_tokens[ti + 1])
            channels[len(joints) - 1] = hier_tokens[ti + 2 : ti + 2 + n_ch]
            ti += 2 + n_ch
        else:
            ti += 1

    frame_time = 1.0 / 30.0
    motion_rows: List[List[float]] = []
    while idx < n_lines:
        s = lines[idx].strip()
        idx += 1
        if not s or s.startswith("Frames:"):
            continue
        if s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            continue
        motion_rows.append([float(x) for x in s.split()])

    if not motion_rows:
        raise ValueError(f"No motion frames found in BVH: {path}")

    frames = np.asarray(motion_rows, dtype=np.float64)
    fps = 1.0 / max(frame_time, 1e-6)
    t_len = frames.shape[0]
    n_joints = len(joints)

    local_t = np.zeros((t_len, n_joints, 3), dtype=np.float64)
    local_r = np.broadcast_to(np.eye(3), (t_len, n_joints, 3, 3)).copy()

    cptr = 0
    for jid, _, _ in joints:
        local_t[:, jid] = offsets[jid]
        if jid in channels:
            ch = channels[jid]
            vals = frames[:, cptr : cptr + len(ch)]
            cptr += len(ch)
            axes = ""
            cols: List[np.ndarray] = []
            for k, ax in enumerate(ch):
                if ax == "Xposition":
                    local_t[:, jid, 0] += vals[:, k]
                elif ax == "Yposition":
                    local_t[:, jid, 1] += vals[:, k]
                elif ax == "Zposition":
                    local_t[:, jid, 2] += vals[:, k]
                elif ax.endswith("rotation"):
                    axes += ax[0].upper()
                    cols.append(vals[:, k])
            if axes:
                local_r[:, jid] = R.from_euler(
                    axes, np.column_stack(cols), degrees=True
                ).as_matrix()

    pos = np.zeros((t_len, n_joints, 3), dtype=np.float64)
    glob_r = np.zeros_like(local_r)
    for jid, _, par in joints:
        if par == -1:
            pos[:, jid] = local_t[:, jid]
            glob_r[:, jid] = local_r[:, jid]
        else:
            pos[:, jid] = pos[:, par] + np.einsum(
                "tij,tj->ti", glob_r[:, par], local_t[:, jid]
            )
            glob_r[:, jid] = glob_r[:, par] @ local_r[:, jid]

    names = [name for _, name, _ in joints]
    return float(fps), names, (pos * float(scale_to_m))


def lafan_bvh_to_smpl24_zup(
    bvh_path: str | Path,
    cfg: PostprocessConfig,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Convert SAM3DBody-cpp LAFAN1 BVH into Z-up SMPL-24 positions (T, 24, 3).

    Verified SAM3DBody-cpp lafan.bvh world axes:
      +X_bvh = dancer left, +Y_bvh = up, +Z_bvh = forward (camera-facing).
    Right-handed mapping to Z-up (+X forward, +Y left, +Z up):
      x_zup = z_bvh, y_zup = x_bvh, z_zup = y_bvh.
    """
    fps, names, pos_bvh = parse_bvh_to_world_positions(bvh_path, scale_to_m=0.01)
    name_to_idx = {n: i for i, n in enumerate(names)}

    # Right-handed rotation: (x_bvh, y_bvh, z_bvh) -> (z_bvh, x_bvh, y_bvh)
    pos_zup = pos_bvh[..., [2, 0, 1]].astype(np.float32)

    t_len = pos_zup.shape[0]
    smpl24 = np.zeros((t_len, 24, 3), dtype=np.float32)
    for out_i, smpl_name in enumerate(SMPL_24_JOINT_NAMES):
        cands = SMPL24_TO_LAFAN_BVH[smpl_name]
        found = next((c for c in cands if c in name_to_idx), None)
        if found is None:
            raise KeyError(
                f"Expected LAFAN1 BVH joint {cands} for SMPL '{smpl_name}' not found in {bvh_path}"
            )
        smpl24[:, out_i] = pos_zup[:, name_to_idx[found]]

    if cfg.center_initial_xy:
        xy0 = smpl24[0, 0, :2].copy()
        smpl24[:, :, :2] -= xy0[None, None, :]

    if cfg.align_ground_z:
        # Lowest quantile across ankles (7, 8) and toes (10, 11)
        foot_z = smpl24[:, [7, 8, 10, 11], 2]
        ground_z = float(np.percentile(np.min(foot_z, axis=1), 5.0))
        smpl24[:, :, 2] -= ground_z

    root_transl = smpl24[:, 0, :].astype(np.float32).copy()
    return smpl24, float(fps), root_transl


def _find_bvh_frame_count(bvh_path: Path) -> int:
    for line in bvh_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("Frames:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 0
    return 0


def _build_runtime_env(cfg: SAM3DBodyConfig) -> Dict[str, str]:
    env = os.environ.copy()
    lib_dirs: List[str] = []

    ort_dir = Path(cfg.ort_lib_dir).resolve()
    if ort_dir.is_dir():
        lib_dirs.append(str(ort_dir))

    # Include active venv site-packages/nvidia/{cu13,cudnn}/lib so ORT CUDA EP finds CUDA/cuDNN.
    # Avoid .resolve() on sys.executable because uv's venv python is a symlink outside .venv/.
    candidate_libs = (
        Path(sys.prefix) / "lib",
        Path(sys.executable).parent.parent / "lib",
    )
    seen_dirs = set(lib_dirs)
    for pkg_root in candidate_libs:
        for nvidia_lib in sorted(pkg_root.glob("python*/site-packages/nvidia/*/lib")):
            resolved = str(nvidia_lib.resolve())
            if nvidia_lib.is_dir() and resolved not in seen_dirs:
                seen_dirs.add(resolved)
                lib_dirs.append(resolved)

    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.append(existing)
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
    return env


class SAM3DBodyBackend:
    """Runs compiled SAM3DBody-cpp offline_sam_3dbody_render and exports LAFAN1 BVH."""

    def __init__(self, cfg: SAM3DBodyConfig) -> None:
        self.cfg = cfg

    def _validate_assets(self) -> Tuple[Path, Path, Path]:
        bin_path = Path(self.cfg.binary_path).resolve()
        onnx_dir = Path(self.cfg.onnx_dir).resolve()
        bvh_tpl = Path(self.cfg.bvh_template).resolve()

        if not bin_path.is_file():
            raise FileNotFoundError(
                f"SAM3DBody-cpp binary not found: {bin_path}. Build it first with CMake."
            )
        if not onnx_dir.is_dir():
            raise FileNotFoundError(f"SAM3DBody ONNX directory not found: {onnx_dir}")
        if not bvh_tpl.is_file():
            raise FileNotFoundError(f"BVH template not found: {bvh_tpl}")
        return bin_path, onnx_dir, bvh_tpl

    def extract_bvh(
        self,
        video_path: str | Path,
        output_bvh_path: str | Path,
    ) -> Path:
        """Run offline_sam_3dbody_render on video_path and save primary subject BVH."""
        bin_path, onnx_dir, bvh_tpl = self._validate_assets()
        src_video = Path(video_path).resolve()
        if not src_video.is_file():
            raise FileNotFoundError(f"Video not found: {src_video}")

        final_bvh = Path(output_bvh_path)
        final_bvh.parent.mkdir(parents=True, exist_ok=True)
        raw_base = final_bvh.parent / "_sam3dbody_raw.bvh"
        for old in final_bvh.parent.glob("_sam3dbody_raw*.bvh"):
            old.unlink()

        cmd: List[str] = [
            str(bin_path),
            "--onnx-dir",
            str(onnx_dir),
            "--gguf",
            str(onnx_dir / "pipeline.gguf"),
            "--yolo",
            str(onnx_dir / "yolo.onnx"),
            "--backbone",
            self.cfg.backbone_name,
            "--bvh-template",
            str(bvh_tpl),
            "--from",
            str(src_video),
            "--bvh",
            str(raw_base),
            "--cuda",
            str(self.cfg.cuda_device),
            "--smoothing",
            self.cfg.smoothing,
            "--bw-cutoff",
            str(self.cfg.bw_cutoff),
            "--max-persons",
            str(self.cfg.max_persons),
        ]
        if not self.cfg.refined_pose:
            cmd.append("--no-refined-pose")
        if self.cfg.interpolate_jitter:
            cmd.append("--interpolate-jitter")
        if self.cfg.foot_contact:
            cmd.append("--foot-contact")
        if self.cfg.static_scene:
            cmd.append("--static-scene")

        res = subprocess.run(
            cmd,
            env=_build_runtime_env(self.cfg),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"offline_sam_3dbody_render failed (exit {res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
            )

        candidates = sorted(final_bvh.parent.glob("_sam3dbody_raw*.bvh"))
        if not candidates:
            raise RuntimeError(
                f"SAM3DBody-cpp produced no BVH files in {final_bvh.parent}.\n"
                f"STDOUT:\n{res.stdout[-1000:]}"
            )

        best: Optional[Path] = final_bvh.parent / "_sam3dbody_raw_0.bvh"
        if best is None or not best.is_file():
            best = max(candidates, key=_find_bvh_frame_count)

        shutil.copy2(best, final_bvh)
        for tmp in candidates:
            tmp.unlink(missing_ok=True)
        return final_bvh
