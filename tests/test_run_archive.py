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


def _write_dummy_pipeline_config(tmp_path: Path) -> Path:
    role_cfg = tmp_path / "dummy.yaml"
    role_cfg.write_text("placeholder: true\n")
    cfg = tmp_path / "pipeline.yaml"
    configs = {
        role: str(role_cfg) for role in ("vision", "retargeting", "trajectory_opt", "robot", "control")
    }
    cfg.write_text(yaml.safe_dump({"pipeline": {"name": "test_batch", "configs": configs}}))
    return cfg


def test_pipeline_direct_motion_and_batch_and_auto_cache(tmp_path, monkeypatch):
    """Verify --motion direct run, run_pipeline_batch, and video auto-cache hit."""
    import numpy as np
    from video_to_movement.common import HumanMotionData
    from video_to_movement.pipeline import run_pipeline_batch
    from video_to_movement.vision import save_vision_cache_entry, vision_entry_dir

    cfg = _write_dummy_pipeline_config(tmp_path)
    archive = tmp_path / "runs"
    store = tmp_path / "vision_motions"
    raw_dir = tmp_path / "raw_videos" / "short"
    raw_dir.mkdir(parents=True)

    motion = HumanMotionData(
        fps=30.0,
        model_type="smpl",
        root_transl=np.zeros((4, 3), dtype=np.float32),
        global_orient=np.zeros((4, 3), dtype=np.float32),
        body_pose=np.zeros((4, 63), dtype=np.float32),
        foot_contact=np.ones((4, 2), dtype=np.float32),
        keypoints_3d=np.zeros((4, 24, 3), dtype=np.float32),
        metadata={"backend": "gvhmr"},
    )

    vid1 = raw_dir / "clip-a.mp4"
    vid2 = raw_dir / "clip-b.mp4"
    vid1.write_bytes(b"video-a")
    vid2.write_bytes(b"video-b")
    e1 = store / "gvhmr" / "short" / "clip-a"
    e2 = store / "gvhmr" / "short" / "clip-b"
    save_vision_cache_entry(e1, vid1, motion, backend="gvhmr")
    save_vision_cache_entry(e2, vid2, motion, backend="gvhmr")

    def fake_stages(src_video, cfgs, run_dir, render_video, *, motion_path=None, vision_store=None, refresh_vision=False):
        vision_dir = run_dir / "vision"
        vision_dir.mkdir(exist_ok=True)
        if motion_path is not None:
            mode = "motion"
            backend = "gvhmr"
            (vision_dir / "motion.npz").write_bytes(Path(motion_path).read_bytes())
        else:
            hit = runner.load_cached_vision_motion(src_video, backend="sam3dbody", store_root=vision_store)
            if hit is not None and not refresh_vision:
                mode = "cache"
            else:
                mode = "extract"
                ed = vision_entry_dir(src_video, backend="sam3dbody", store_root=vision_store)
                save_vision_cache_entry(ed, src_video, motion, backend="sam3dbody")
            backend = "sam3dbody"
        return {
            "vision_source": {"mode": mode, "backend": backend},
            "outputs": {},
            "physical_constraints": {"grounded_foot_float_median_mm": 0.0},
            "physical_feasibility": {"status": "passed", "violations": [], "unchecked": []},
            "optimization_metrics": {"rms_jerk_rad_s3": 100.0},
        }

    monkeypatch.setattr(runner, "_run_stages", fake_stages)

    # 1) Direct motion_path run preserves entry folder name & gvhmr backend
    single = runner.run_pipeline(motion_path=e1, pipeline_config_path=cfg, runs_dir=archive, experiment="m_single")
    assert single["vision_source"]["mode"] == "motion"
    assert single["run_id"].split("-")[1:3] == ["clip", "a"]
    manifest = json.loads((Path(single["run_dir"]) / "run.json").read_text())
    assert manifest["input_kind"] == "vision_motion"
    assert manifest["vision_backend"] == "gvhmr"

    # 2) Batch over cached directory produces batch-*.json summary
    batch = run_pipeline_batch(
        motion_target=store,
        vision_backend="gvhmr",
        pipeline_config_path=cfg,
        runs_dir=archive,
        experiment="m_batch",
    )
    assert batch["total"] == 2 and batch["succeeded"] == 2 and batch["failed"] == 0
    assert Path(batch["summary_path"]).is_file()

    # 3) Video auto-cache: miss writes cache, second run hits cache
    first = runner.run_pipeline(video_path=vid1, pipeline_config_path=cfg, runs_dir=archive, vision_store=store)
    second = runner.run_pipeline(video_path=vid1, pipeline_config_path=cfg, runs_dir=archive, vision_store=store)
    assert first["vision_source"]["mode"] == "extract"
    assert second["vision_source"]["mode"] == "cache"
