"""Storage and provenance for one pipeline execution."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def reserve_run(root: Path, experiment: str, video: Path) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", experiment):
        raise ValueError(f"Invalid experiment name: {experiment!r}")
    parent = root / experiment
    parent.mkdir(parents=True, exist_ok=True)
    raw_name = (
        video.parent.name
        if video.name == "motion.npz" and video.parent.name
        else video.stem
    )
    clip = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_name).strip("-")[:40] or "video"
    time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{time}-{clip}-", dir=parent))


def source_info(video: Path) -> dict:
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(video), "sha256": digest.hexdigest()}


def code_info() -> dict:
    repo = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(repo), *args],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def snapshot_configs(run_dir: Path, pipeline_config: bytes, configs: dict) -> dict[str, Path]:
    directory = run_dir / "config"
    directory.mkdir()
    (directory / "pipeline.yaml").write_bytes(pipeline_config)
    snapshots = {}
    for role in ("vision", "retargeting", "trajectory_opt", "robot", "control"):
        target = directory / f"{role}.yaml"
        shutil.copyfile(configs[role], target)
        snapshots[role] = target
    return snapshots


def save_manifest(run_dir: Path, record: dict) -> None:
    marker = run_dir / "run.json"
    draft = marker.with_suffix(".json.tmp")
    draft.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    draft.replace(marker)
