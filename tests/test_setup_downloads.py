import io
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from urllib import request

import pytest


SETUP_DIR = Path(__file__).resolve().parents[1] / "scripts" / "setup"


@pytest.fixture
def run_setup_script(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    shutil.copytree(SETUP_DIR, repo / "scripts" / "setup")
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
    papers = list((repo / "reference" / "papers").rglob("*.pdf"))
    assert papers and len(papers) == len(downloaded_urls)
    assert not (repo / "scripts" / "papers").exists()


@pytest.mark.parametrize(
    ("situation", "folder", "duration"),
    [("sBM", "short", 12), ("sFM", "long", 48)],
)
def test_video_group_download_and_reuse(
    run_setup_script, monkeypatch, situation, folder, duration
):
    repo, run = run_setup_script
    genres = ["PO", "LO", "WA", "MH", "JS", "LH"]
    sequence_ids = [f"g{genre}_{situation}_c01_d01_m{genre}0_ch01" for genre in genres]
    requests = []

    def download(url_request, *, timeout):
        requests.append(url_request.full_url)
        if url_request.full_url.endswith(".csv"):
            return io.BytesIO("\n".join(sequence_ids).encode())
        if url_request.get_method() == "HEAD":
            response = io.BytesIO()
            response.headers = {"Content-Length": "40000000"}
            return response
        return io.BytesIO(bytes(500_000))

    def probe(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, stdout=f"h264,1920,1080,60/1,{duration}\n", stderr=""
        )

    monkeypatch.setattr(request, "urlopen", download)
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", probe)
    run("download_dance_videos.py", "--situation", situation)
    first_run_requests = len(requests)
    assert first_run_requests > len(genres)
    run("download_dance_videos.py", "--situation", situation)
    assert len(requests) == first_run_requests
    videos = list((repo / "data" / "raw_videos" / folder).glob("*.mp4"))
    assert len(videos) == len(genres)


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
