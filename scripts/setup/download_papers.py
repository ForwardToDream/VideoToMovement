#!/usr/bin/env python3
"""Download and validate PDFs in reference/papers/."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "reference" / "papers"
MIN_PDF_BYTES = 50 * 1024
USER_AGENT = "VideoToMovement-ResearchDownloader/0.1"
MAX_WORKERS = 4
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class PaperSpec:
    subdir: str
    filename: str
    url: str
    title: str


def load_papers() -> list[PaperSpec]:
    manifest = ROOT_DIR / "scripts" / "resources.json"
    groups = json.loads(manifest.read_text(encoding="utf-8"))["papers"]
    papers = [PaperSpec(group, **entry) for group, entries in groups.items() for entry in entries]
    destinations = set()
    for paper in papers:
        key = (paper.subdir, paper.filename)
        if any(not part or part == ".." or pathlib.Path(part).name != part for part in key):
            raise ValueError(f"Invalid paper destination: {key}")
        if key in destinations or not paper.filename.endswith(".pdf") or not paper.url.startswith("https://"):
            raise ValueError(f"Duplicate or invalid paper: {key}")
        destinations.add(key)
    return papers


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
    last_err = "unknown error"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with tempfile.TemporaryDirectory(dir=target_dir, prefix=".download-") as temp_dir:
                tmp_path = pathlib.Path(temp_dir) / target.name
                with urllib.request.urlopen(req, timeout=90) as resp, tmp_path.open("wb") as f:
                    shutil.copyfileobj(resp, f)
                if not is_valid_pdf(tmp_path):
                    last_err = "invalid PDF header or <= 50 KB"
                    continue
                size_kb = tmp_path.stat().st_size // 1024
                tmp_path.replace(target)
                return True, f"OK ({size_kb} KB)"
        except OSError as exc:
            last_err = str(exc)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                break
            if attempt < MAX_ATTEMPTS:
                time.sleep(2.0 * attempt)
    return False, f"FAIL ({last_err})"


def main() -> int:
    papers = load_papers()
    failed: list[tuple[PaperSpec, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        jobs = {pool.submit(download_one, spec): spec for spec in papers}
        for idx, future in enumerate(as_completed(jobs), start=1):
            spec = jobs[future]
            try:
                ok, status = future.result()
            except OSError as exc:
                ok, status = False, str(exc)
            tag = "PASS" if ok else "FAIL"
            print(f"[{idx:02d}/{len(papers)}] {tag} | {spec.subdir}/{spec.filename} -> {status}", flush=True)
            if not ok:
                failed.append((spec, status))

    print(f"\nTotal: {len(papers)} | Passed: {len(papers) - len(failed)} | Failed: {len(failed)}")
    if failed:
        print("Failed papers:", flush=True)
        for spec, status in failed:
            print(f"  - {spec.subdir}/{spec.filename}: {status}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
