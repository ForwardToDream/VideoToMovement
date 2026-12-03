import hashlib
import json
from pathlib import Path

import pytest
import yaml

from video_to_movement.pipeline import runner


def test_repeated_runs_keep_independent_inputs_and_configs(tmp_path, monkeypatch):
    original = tmp_path / "vision.yaml"
    original.write_text("vision:\n  target_fps: 30.0\n")
    config = tmp_path / "pipeline.yaml"
    configs = {
        role: str(original) for role in ("vision", "retargeting", "trajectory_opt", "robot", "control")
    }
    config.write_text(yaml.safe_dump({"pipeline": {"name": "test", "configs": configs}}))
    archive = tmp_path / "runs"

    def sample(folder, data):
        dest = tmp_path / folder / "clip.mp4"
        dest.parent.mkdir()
        dest.write_bytes(data)
        return dest

    def run_stages(video, configs, run_dir, render_video):
        assert all(path.parent == run_dir / "config" for path in configs.values())
        path = run_dir / "vision" / "sample.bin"
        path.parent.mkdir()
        path.write_bytes(video.read_bytes())
        return {"outputs": {"sample": "vision/sample.bin"}}

    monkeypatch.setattr(runner, "_run_stages", run_stages)
    first = runner.run_pipeline(sample("a", b"one"), config, runs_dir=archive)
    original.write_text("vision:\n  target_fps: 15.0\n")
    second = runner.run_pipeline(sample("b", b"two"), config, runs_dir=archive)
    assert first["run_id"] != second["run_id"]
    for run, data, fps in [(first, b"one", 30.0), (second, b"two", 15.0)]:
        directory = Path(run["run_dir"])
        manifest = json.loads((directory / "run.json").read_text())
        report = json.loads((directory / manifest["report"]).read_text())
        assert manifest["status"] == "succeeded"
        assert manifest["input"]["sha256"] == hashlib.sha256(data).hexdigest()
        assert manifest["vision_backend"] == "sam3dbody"
        assert (directory / report["outputs"]["sample"]).read_bytes() == data
        assert yaml.safe_load((directory / "config/vision.yaml").read_text())["vision"][
            "target_fps"
        ] == fps


def test_failed_run_keeps_an_error_record(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"clip")
    config = tmp_path / "pipeline.yaml"
    config.write_text("pipeline:\n  name: test\n  configs: {}\n")
    archive = tmp_path / "runs"

    with pytest.raises(KeyError, match="vision"):
        runner.run_pipeline(video, config, runs_dir=archive)

    run, = (archive / "test").iterdir()
    manifest = json.loads((run / "run.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "KeyError"
    assert not (run / "report.json").exists()
