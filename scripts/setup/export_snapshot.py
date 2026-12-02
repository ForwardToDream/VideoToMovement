#!/usr/bin/env python3
"""Strip Git tooling from a staged checkout or back it up during migration."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


GIT_FILES = {".git", ".gitattributes", ".gitignore", ".gitkeep", ".gitmodules"}
HOSTING_FILES = {".github/workflows", ".github/dependabot.yml"}


def git_artifacts(checkout):
    for directory, dirs, files in os.walk(checkout):
        parent = Path(directory)
        for name in dirs + files:
            path = parent / name
            if name in GIT_FILES or path.relative_to(checkout).as_posix() in HOSTING_FILES:
                if name in dirs:
                    dirs.remove(name)
                yield path


def git_value(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True
    ).strip()


def export_snapshot(checkout, expected_url, backup_root):
    url = git_value(checkout, "config", "--get", "remote.origin.url")
    if url != expected_url:
        raise ValueError(f"Unexpected origin in {checkout}; kept the existing checkout")
    revision = git_value(checkout, "rev-parse", "--verify", "HEAD")
    source = f"{url}\n{revision}\n"
    marker = checkout / ".upstream-source"
    if marker.exists() or marker.is_symlink():
        raise ValueError(f"{marker} already exists")

    artifacts = list(git_artifacts(checkout))
    if backup_root is None:
        for path in artifacts:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        marker.write_text(source, encoding="utf-8")
        return

    backup_root.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=f"{checkout.name}-", dir=backup_root))
    moved = []
    created_marker = False
    try:
        for path in artifacts:
            relative = path.relative_to(checkout)
            destination = backup / relative
            if path.name == ".git":
                destination = destination.with_name("git-metadata")
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
            moved.append((path, destination))
        (backup / ".upstream-source").write_text(source, encoding="utf-8")
        with marker.open("x", encoding="utf-8") as record:
            created_marker = True
            record.write(source)
    except BaseException:
        if created_marker:
            marker.unlink(missing_ok=True)
        for path, destination in reversed(moved):
            destination.rename(path)
        shutil.rmtree(backup)
        raise
    print(f"[BACKUP] {backup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("expected_url")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--backup", type=Path)
    args = parser.parse_args()
    try:
        export_snapshot(args.checkout, args.expected_url, args.backup)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
