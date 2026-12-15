#!/usr/bin/env python3
"""Download stationary, single-dancer, front-view dance videos from AIST Dance DB."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "raw_videos"
AIST = json.loads((ROOT_DIR / "scripts" / "resources.json").read_text(encoding="utf-8"))["aist++"]
USER_AGENT = "VideoToMovement-DatasetDownloader/0.1"

GROUPS = AIST["situations"]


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
    if not math.isfinite(duration) or duration < min_duration:
        return False, f"duration {duration:.2f}s < min_duration {min_duration:.2f}s"
    return True, out


def prepare_clip(out_path: pathlib.Path, sequence: str, min_duration: float, old_group: str) -> tuple[bool, str]:
    valid, info = validate_mp4_with_ffprobe(out_path, min_duration)
    if valid:
        return True, f"SKIP ({info})"

    old_dir = OUT_DIR / old_group
    legacy_slug = out_path.stem.replace("-", "_")
    for legacy in (old_dir / f"{out_path.stem}-{old_group}.mp4", old_dir / f"{legacy_slug}_{sequence}.mp4"):
        valid, info = validate_mp4_with_ffprobe(legacy, min_duration)
        if valid:
            legacy.replace(out_path)
            return True, f"RENAMED ({info})"

    url = f"{AIST['base_url']}/{sequence}.mp4"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".download-") as temp_dir:
            tmp_path = pathlib.Path(temp_dir) / out_path.name
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as f:
                shutil.copyfileobj(resp, f)
            ok, info = validate_mp4_with_ffprobe(tmp_path, min_duration)
            if not ok:
                return False, f"FAIL validation ({info})"
            size_mb = tmp_path.stat().st_size / (1024 * 1024)
            tmp_path.replace(out_path)
            return True, f"OK ({size_mb:.2f} MB | {info})"
    except OSError as exc:
        return False, f"FAIL ({exc}) [{url}]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download stationary AIST Dance DB clips by situation and min duration."
    )
    parser.add_argument(
        "--situation",
        choices=["all", *sorted(GROUPS)],
        default=AIST["default_situation"],
        help="AIST filming situation (default: %(default)s).",
    )
    parser.add_argument(
        "--min-duration",
        "--min_duration",
        type=float,
        default=None,
        help="Minimum clip duration in seconds (defaults to the configured situation minimum).",
    )
    return parser.parse_args()


def download_group(code: str, clips: list[dict], min_duration: float | None) -> bool:
    situation = GROUPS[code]
    group = situation["legacy_dir"]
    if min_duration is None:
        min_duration = situation["min_duration"]
    if not math.isfinite(min_duration) or min_duration < 0:
        print("Minimum duration must be finite and nonnegative.", file=sys.stderr)
        return False

    if not clips:
        print(f"No {group} videos in the catalog.", file=sys.stderr)
        return False
    passed = 0
    for index, entry in enumerate(clips, start=1):
        out_path = OUT_DIR / entry["file"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, result = prepare_clip(out_path, entry["id"], min_duration, group)
        tag = "PASS" if ok else "FAIL"
        print(f"[{index}/{len(clips)}] {tag} | {out_path.name} -> {result}")
        passed += int(ok)

    print(f"\nSummary: {passed}/{len(clips)} {group} videos ready")
    return passed == len(clips)


def main() -> int:
    args = parse_args()
    if shutil.which("ffprobe") is None:
        print("ffprobe is required to validate dance videos.", file=sys.stderr)
        return 1

    catalog = json.loads((OUT_DIR / "catalog.json").read_text(encoding="utf-8"))
    codes = GROUPS if args.situation == "all" else [args.situation]
    status = 0
    for code in codes:
        clips = [entry for entry in catalog["aist++"] if entry["id"].split("_")[1] == code]
        if not download_group(code, clips, args.min_duration):
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
