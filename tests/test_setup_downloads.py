import io
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from urllib import request

import pytest

SETUP_DIR = Path(__file__).resolve().parents[1] / "scripts" / "setup"
MANIFEST = SETUP_DIR.parent / "resources.json"
CATALOG_PATH = SETUP_DIR.parents[1] / "data" / "raw_videos" / "catalog.json"


@pytest.fixture
def run_setup_script(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    shutil.copytree(SETUP_DIR, repo / "scripts" / "setup")
    shutil.copyfile(MANIFEST, repo / "scripts" / MANIFEST.name)
    catalog = repo / "data" / "raw_videos" / CATALOG_PATH.name
    catalog.parent.mkdir(parents=True)
    shutil.copyfile(CATALOG_PATH, catalog)
    monkeypatch.chdir(tmp_path)

    def run(name, *args):
        script = repo / "scripts" / "setup" / name
        monkeypatch.setattr(sys, "argv", [str(script), *args])
        with pytest.raises(SystemExit) as result:
            runpy.run_path(str(script), run_name="__main__")
        assert result.value.code == 0

    return repo, run


def test_papers_download_into_reference_and_are_reused(run_setup_script, monkeypatch):
    repo, run = run_setup_script
    downloaded_urls = []

    def download(url_request, *, timeout):
        downloaded_urls.append(url_request.full_url)
        return io.BytesIO(b"%PDF-" + bytes(52 * 1024))

    monkeypatch.setattr(request, "urlopen", download)
    monkeypatch.setattr("time.sleep", lambda _: None)
    for _ in range(2):
        run("download_papers.py")
    groups = json.loads(MANIFEST.read_text())["papers"]
    papers = repo / "reference" / "papers"
    assert sorted(downloaded_urls) == sorted(item["url"] for items in groups.values() for item in items)
    assert {p.relative_to(papers) for p in papers.rglob("*.pdf")} == {
        Path(group, item["filename"]) for group, items in groups.items() for item in items
    }
    assert not (repo / "scripts" / "papers").exists()


def test_clone_reuses_manifest_snapshots_and_reports_conflicts(run_setup_script, monkeypatch):
    repo, _ = run_setup_script
    manifest = json.loads(MANIFEST.read_text())
    markers = []
    for section, root_name in (("repositories", "third_party"), ("robot_repositories", "robots")):
        for group, items in manifest.get(section, {}).items():
            for item in items:
                dest = repo / "reference" / root_name / group / item["name"]
                dest.mkdir(parents=True)
                marker = dest / ".upstream-source"
                marker.write_text(f"{item['url']}\n{'a' * 40}\n")
                markers.append(marker)

    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    command = ["bash", str(repo / "scripts" / "setup" / "clone_repos.sh")]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    assert result.stdout.count("[SKIP]") == len(markers)
    markers[0].write_text("unrecognized")
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=10)
    assert result.returncode == 1 and "Failed    : 1" in result.stdout
    assert markers[0].read_text() == "unrecognized"


@pytest.mark.parametrize(
    ("situation", "folder", "duration"),
    [("sBM", "short", 12), ("sFM", "long", 48), ("all", "both", 48)],
)
def test_video_group_download_and_reuse(
    run_setup_script, monkeypatch, situation, folder, duration
):
    repo, run = run_setup_script
    catalog = json.loads(CATALOG_PATH.read_text())
    clips = {
        entry["file"]: entry["id"] for entry in catalog["aist++"]
        if situation == "all" or f"_{situation}_" in entry["id"]
    }
    raw = repo / "data" / "raw_videos"
    old_short_video = raw / "short" / "ballet_jazz_gJB_sBM_c01_d07_mJB0_ch01.mp4"
    if folder == "short":
        old_short_video.parent.mkdir()
        old_short_video.write_bytes(b"a" * 500_000)
    requests = []

    def download(url_request, *, timeout):
        requests.append(url_request.full_url)
        return io.BytesIO(bytes(500_000))

    def probe(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, stdout=f"h264,1920,1080,60/1,{duration}\n", stderr=""
        )

    monkeypatch.setattr(request, "urlopen", download)
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", probe)
    run("download_dance_videos.py", "--situation", situation)
    expected_downloads = set(clips.values())
    if folder == "short":
        expected_downloads.remove("gJB_sBM_c01_d07_mJB0_ch01")
        assert not old_short_video.exists()
        assert (raw / "aistpp/ballet-jazz.mp4").read_bytes() == b"a" * 500_000
    base_url = json.loads(MANIFEST.read_text())["aist++"]["base_url"]
    expected_urls = sorted(f"{base_url}/{clip}.mp4" for clip in expected_downloads)
    assert sorted(requests) == expected_urls
    run("download_dance_videos.py", "--situation", situation)
    assert sorted(requests) == expected_urls
    assert {p.relative_to(raw).as_posix() for p in raw.rglob("*.mp4")} == set(clips)


@pytest.mark.parametrize("migrate", [False, True])
def test_export_reference_snapshot(tmp_path, migrate):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True
        ).strip()

    url = "https://example.invalid/upstream.git"
    git("init", "-q")
    git("remote", "add", "origin", url)
    (checkout / "LICENSE").write_text("License text", encoding="utf-8")
    git("add", "LICENSE")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "Initial source")
    revision = git("rev-parse", "HEAD")
    (checkout / ".gitignore").write_text("scratch/\n", encoding="utf-8")
    workflow = checkout / ".github" / "workflows" / "test.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("name: test\n", encoding="utf-8")

    backup_root = tmp_path / "backups"
    mode = ["--backup", str(backup_root)] if migrate else ["--staged"]
    subprocess.run(
        [sys.executable, str(SETUP_DIR / "export_snapshot.py"), str(checkout), url, *mode],
        check=True,
    )

    assert (checkout / ".upstream-source").read_text().splitlines() == [url, revision]
    assert (checkout / "LICENSE").read_text() == "License text"
    assert not (checkout / ".git").exists()
    assert not (checkout / ".gitignore").exists()
    assert not workflow.exists()
    if migrate:
        backup, = backup_root.iterdir()
        assert (backup / "git-metadata" / "HEAD").is_file()
        assert (backup / ".gitignore").is_file()
        assert (backup / workflow.relative_to(checkout)).is_file()
    else:
        assert not backup_root.exists()
