#!/usr/bin/env python3
"""Download and validate PDFs in reference/papers/."""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "reference" / "papers"
MIN_PDF_BYTES = 50 * 1024
USER_AGENT = "VideoToMovement-ResearchDownloader/0.1"


@dataclass(frozen=True)
class PaperSpec:
    subdir: str
    filename: str
    url: str
    title: str


PAPERS: list[PaperSpec] = [
    # 01_vision_3d_pose
    PaperSpec(
        "01_vision_3d_pose",
        "2022_ViTPose_2204.12484.pdf",
        "https://arxiv.org/pdf/2204.12484.pdf",
        "ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2022_ViTPosePlusPlus_2212.04246.pdf",
        "https://arxiv.org/pdf/2212.04246.pdf",
        "ViTPose++: Vision Transformer for Generic Body Pose Estimation",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2019_SMPLX_1904.05866.pdf",
        "https://arxiv.org/pdf/1904.05866.pdf",
        "Expressive Body Capture: 3D Hands, Face, and Body from a Single Image (SMPL-X)",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2023_SLAHMR_2302.12827.pdf",
        "https://arxiv.org/pdf/2302.12827.pdf",
        "Decoupling Human and Camera Motion from Videos in the Wild (SLAHMR)",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2023_WHAM_2312.07530.pdf",
        "https://arxiv.org/pdf/2312.07530.pdf",
        "WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2024_TRAM_2403.17346.pdf",
        "https://arxiv.org/pdf/2403.17346.pdf",
        "TRAM: Global Trajectory and Motion of 3D Humans from in-the-wild Videos",
    ),
    PaperSpec(
        "01_vision_3d_pose",
        "2024_GVHMR_2409.06662.pdf",
        "https://arxiv.org/pdf/2409.06662.pdf",
        "World-Grounded Human Motion Recovery via Gravity-View Coordinates (GVHMR)",
    ),
    # 02_motion_retargeting
    PaperSpec(
        "02_motion_retargeting",
        "2025_GMR_RetargetingMatters_2510.02252.pdf",
        "https://arxiv.org/pdf/2510.02252.pdf",
        "Retargeting Matters: General Motion Retargeting for Humanoid Motion Tracking",
    ),
    PaperSpec(
        "02_motion_retargeting",
        "2025_PyRoki_2505.03728.pdf",
        "https://arxiv.org/pdf/2505.03728.pdf",
        "PyRoki: A Modular Toolkit for Robot Kinematic Optimization",
    ),
    PaperSpec(
        "02_motion_retargeting",
        "2026_UMR_2609.02134.pdf",
        "https://arxiv.org/pdf/2609.02134.pdf",
        "Unified Motion Retargeting for Humanoids with Learned Point Cloud Correspondence (UMR)",
    ),
    PaperSpec(
        "02_motion_retargeting",
        "2023_PHC_2305.06456.pdf",
        "https://arxiv.org/pdf/2305.06456.pdf",
        "Perpetual Humanoid Control for Real-time Simulated Avatars (PHC)",
    ),
    # 03_trajectory_optimization
    PaperSpec(
        "03_trajectory_optimization",
        "2017_TOPPRA_1707.07239.pdf",
        "https://arxiv.org/pdf/1707.07239.pdf",
        "TOPP-RA: A New Approach to Time-Optimal Path Parameterization based on Reachability Analysis",
    ),
    PaperSpec(
        "03_trajectory_optimization",
        "2018_Pinocchio_Derivatives_1803.06554.pdf",
        "https://arxiv.org/pdf/1803.06554.pdf",
        "Analytical Derivatives of Rigid Body Dynamics Algorithms",
    ),
    PaperSpec(
        "03_trajectory_optimization",
        "2019_Crocoddyl_1909.04947.pdf",
        "https://arxiv.org/pdf/1909.04947.pdf",
        "Crocoddyl: An Efficient and Versatile Framework for Multi-Contact Optimal Control",
    ),
    # 04_control_and_rl_tracking
    PaperSpec(
        "04_control_and_rl_tracking",
        "2026_SuperMimic_2610.28480.pdf",
        "https://arxiv.org/pdf/2610.28480",
        "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2015_TSID_1508.06575.pdf",
        "https://arxiv.org/pdf/1508.06575.pdf",
        "Prioritized motion-force control of constrained fully-actuated robots: Task Space Inverse Dynamics (TSID)",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_ExBody_2402.16796.pdf",
        "https://arxiv.org/pdf/2402.16796.pdf",
        "Expressive Whole-Body Control for Humanoid Robots (ExBody)",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_H2O_2403.04436.pdf",
        "https://arxiv.org/pdf/2403.04436.pdf",
        "Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation (H2O)",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_OmniH2O_2406.08858.pdf",
        "https://arxiv.org/pdf/2406.08858.pdf",
        "OmniH2O: Universal and Dexterous Human-to-Humanoid Whole-Body Teleoperation and Learning",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_HumanPlus_2406.10454.pdf",
        "https://arxiv.org/pdf/2406.10454.pdf",
        "HumanPlus: Humanoid Shadowing and Imitation from Humans",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_HOVER_2410.21229.pdf",
        "https://arxiv.org/pdf/2410.21229.pdf",
        "HOVER: Versatile Neural Whole-Body Controller for Humanoid Robots",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2024_ExBody2_2412.13196.pdf",
        "https://arxiv.org/pdf/2412.13196.pdf",
        "ExBody2: Advanced Expressive Humanoid Whole-Body Control",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2025_ASAP_2502.01143.pdf",
        "https://arxiv.org/pdf/2502.01143.pdf",
        "ASAP: Aligning Simulation and Real-World Physics for Learning Agile Humanoid Whole-Body Skills",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2025_TWIST_2505.02833.pdf",
        "https://arxiv.org/pdf/2505.02833.pdf",
        "TWIST: Teleoperated Whole-Body Imitation System",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2025_KungfuBot_PBHC_2506.12851.pdf",
        "https://arxiv.org/pdf/2506.12851.pdf",
        "KungfuBot: Physics-Based Humanoid Whole-Body Control for Learning Highly-Dynamic Skills",
    ),
    PaperSpec(
        "04_control_and_rl_tracking",
        "2025_BeyondMimic_2508.08241.pdf",
        "https://arxiv.org/pdf/2508.08241.pdf",
        "BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion",
    ),
]


def is_valid_pdf(path: pathlib.Path) -> bool:
    if not path.is_file() or path.stat().st_size <= MIN_PDF_BYTES:
        return False
    with path.open("rb") as f:
        header = f.read(5)
    return header == b"%PDF-"


def download_one(spec: PaperSpec) -> tuple[bool, str]:
    target_dir = PAPERS_DIR / spec.subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.filename

    if is_valid_pdf(target):
        size_kb = target.stat().st_size // 1024
        return True, f"SKIP (valid {size_kb} KB)"

    req = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
    try:
        with tempfile.TemporaryDirectory(dir=target_dir, prefix=".download-") as temp_dir:
            tmp_path = pathlib.Path(temp_dir) / target.name
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as f:
                shutil.copyfileobj(resp, f)
            if not is_valid_pdf(tmp_path):
                return False, "FAIL (invalid PDF header or <= 50 KB)"
            size_kb = tmp_path.stat().st_size // 1024
            tmp_path.replace(target)
            return True, f"OK ({size_kb} KB)"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return False, f"FAIL ({exc})"


def main() -> int:
    passed: list[tuple[PaperSpec, str]] = []
    failed: list[tuple[PaperSpec, str]] = []

    for idx, spec in enumerate(PAPERS, start=1):
        ok, status = download_one(spec)
        tag = "PASS" if ok else "FAIL"
        print(f"[{idx:02d}/{len(PAPERS)}] {tag} | {spec.subdir}/{spec.filename} -> {status}")
        if ok:
            passed.append((spec, status))
        else:
            failed.append((spec, status))
        if not status.startswith("SKIP") and idx < len(PAPERS):
            time.sleep(1.0)

    print("\n=== Summary ===")
    print(f"Total: {len(PAPERS)} | Passed: {len(passed)} | Failed: {len(failed)}")
    if failed:
        print("Failed papers:")
        for spec, status in failed:
            print(f"  - {spec.subdir}/{spec.filename}: {status}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
