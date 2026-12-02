#!/usr/bin/env python3
"""Download stationary, single-dancer, front-view dance videos from AIST Dance DB."""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "raw_videos"
AIST_VIDEO_BASE = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M"
USER_AGENT = "VideoToMovement-DatasetDownloader/0.1"

CSV_URL_BY_SITUATION: Dict[str, str] = {
    "sFM": "https://aistdancedb.ongaaccel.jp/data/video_refined/10M/refined_10M_sFM_url.csv",
    "sBM": "https://aistdancedb.ongaaccel.jp/data/video_refined/10M/refined_10M_sBM_url.csv",
}

# 6 upright, rhythmic dance genres (skipping floor-heavy gBR)
TARGET_GENRES: List[Tuple[str, str]] = [
    ("gPO", "pop"),
    ("gLO", "lock"),
    ("gWA", "waack"),
    ("gMH", "middle_hiphop"),
    ("gJS", "street_jazz"),
    ("gLH", "la_hiphop"),
]


def fetch_official_aist_ids(situation: str) -> List[str]:
    """Fetch official AIST <situation>_c01 sequence IDs from refined_10M CSV."""
    csv_url = CSV_URL_BY_SITUATION[situation]
    req = urllib.request.Request(csv_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    pattern = re.compile(
        rf"g[A-Z]{{2}}_{re.escape(situation)}_c01_d\d{{2}}_m[A-Z]{{2}}\d_ch\d{{2}}"
    )
    return sorted(set(pattern.findall(text)))


def candidate_sort_key(seq_id: str) -> Tuple[int, int, str]:
    """Prefer lowest music track index (mXX0 = slowest BPM -> longest duration), then ch01/02."""
    m_music = re.search(r"_m[A-Z]{2}(\d)_", seq_id)
    music_idx = int(m_music.group(1)) if m_music else 9
    m_ch = re.search(r"_ch(\d{2})$", seq_id)
    ch_idx = int(m_ch.group(1)) if m_ch else 99
    return (music_idx, ch_idx, seq_id)


def head_content_length(url: str) -> Optional[int]:
    """Perform an HTTP HEAD request (following redirects) to inspect Content-Length."""
    req = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl is not None and cl.isdigit() else None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None


def validate_mp4_with_ffprobe(
    path: pathlib.Path, min_duration: float
) -> tuple[bool, str]:
    if not path.is_file() or path.stat().st_size < 500_000:
        return False, "file missing or < 500 KB"
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,duration",
        "-of",
        "csv=p=0",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = res.stdout.strip()
    if res.returncode != 0 or not out:
        return False, f"ffprobe failed: {res.stderr.strip()}"
    parts = out.split(",")
    try:
        duration = float(parts[4])
    except (IndexError, ValueError):
        return False, f"unexpected ffprobe output: {out}"
    if duration < min_duration:
        return False, f"duration {duration:.2f}s < min_duration {min_duration:.2f}s"
    return True, out


def download_candidate(
    output_dir: pathlib.Path, slug: str, seq_id: str, min_duration: float
) -> tuple[bool, pathlib.Path, str]:
    out_path = output_dir / f"{slug}_{seq_id}.mp4"
    url = f"{AIST_VIDEO_BASE}/{seq_id}.mp4"

    ok, info = validate_mp4_with_ffprobe(out_path, min_duration)
    if ok:
        return True, out_path, f"SKIP ({info})"

    if min_duration >= 30.0:
        cl = head_content_length(url)
        if cl is not None and cl < 36_000_000:
            return (
                False,
                out_path,
                f"SKIP_HEAD (Content-Length {cl / (1024 * 1024):.2f} MB < 34.3 MB)",
            )

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".download-") as temp_dir:
            tmp_path = pathlib.Path(temp_dir) / out_path.name
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as f:
                shutil.copyfileobj(resp, f)
            ok, info = validate_mp4_with_ffprobe(tmp_path, min_duration)
            if not ok:
                return False, out_path, f"FAIL validation ({info})"
            size_mb = tmp_path.stat().st_size / (1024 * 1024)
            tmp_path.replace(out_path)
            return True, out_path, f"OK ({size_mb:.2f} MB | {info})"
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return False, out_path, f"FAIL ({exc}) [{url}]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download stationary AIST Dance DB clips by situation and min duration."
    )
    parser.add_argument(
        "--situation",
        choices=sorted(CSV_URL_BY_SITUATION.keys()),
        default="sFM",
        help="AIST filming situation: sFM (Advanced 64-beat, ~15-48s) or sBM (Basic 16-beat, ~12s).",
    )
    parser.add_argument(
        "--min-duration",
        "--min_duration",
        type=float,
        default=None,
        help="Minimum clip duration in seconds (defaults to 30.0 for sFM, 0.0 for sBM).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if shutil.which("ffprobe") is None:
        print("ffprobe is required to validate dance videos.", file=sys.stderr)
        return 1

    min_duration = (
        args.min_duration
        if args.min_duration is not None
        else (30.0 if args.situation == "sFM" else 0.0)
    )

    output_dir = OUT_DIR / ("long" if args.situation == "sFM" else "short")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_ids = None

    passed = 0
    for idx, (genre, slug) in enumerate(TARGET_GENRES, start=1):
        progress = f"[{idx}/{len(TARGET_GENRES)}]"
        for path in sorted(output_dir.glob(f"{slug}_{genre}_{args.situation}_c01_*.mp4")):
            valid, info = validate_mp4_with_ffprobe(path, min_duration)
            if valid:
                print(f"{progress} PASS | {path.name} -> SKIP ({info})")
                break
        else:
            if all_ids is None:
                try:
                    all_ids = fetch_official_aist_ids(args.situation)
                except OSError as exc:
                    print(f"Could not fetch the AIST {args.situation} list: {exc}", file=sys.stderr)
                    return 1
                print(f"Found {len(all_ids)} official AIST {args.situation}_c01 sequence IDs.")

            candidates = sorted(
                (seq_id for seq_id in all_ids if seq_id.startswith(f"{genre}_")),
                key=candidate_sort_key,
            )
            for seq_id in candidates:
                ok, out_path, msg = download_candidate(output_dir, slug, seq_id, min_duration)
                if ok:
                    print(f"{progress} PASS | {out_path.name} -> {msg}")
                    break
                print(f"  [try] {seq_id}: {msg}")
            else:
                print(
                    f"{progress} FAIL | {genre} ({slug}): "
                    f"no candidate satisfied min_duration={min_duration:.1f}s"
                )
                continue
        passed += 1

    print(f"\nSummary: {passed}/{len(TARGET_GENRES)} {args.situation} videos ready in {output_dir}")
    return 0 if passed == len(TARGET_GENRES) else 1


if __name__ == "__main__":
    sys.exit(main())
