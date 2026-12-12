"""S17 model and motion adapter for the upstream SuperMimic GenCoord runner."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .tracking import Tracking


def robot_spec(env):
    # mjlab owns the ground, position actuators and scene. Keep the S17 inertias
    # and collision geometry. Omit render meshes for headless training.
    xml = ET.parse(env.cfg.mjcf_xml).getroot()
    for child in list(xml):
        if child.tag not in {"compiler", "default", "worldbody"}:
            xml.remove(child)
    xml.find("compiler").attrib.pop("meshdir")
    for geom in xml.iter("geom"):
        geom.attrib.pop("material", None)
    world = xml.find("worldbody")
    for item in list(world):
        if item.tag != "body":
            world.remove(item)
    feet = env.robot.pose_landmarks
    for body in world.iter("body"):
        for i, geom in enumerate(body.findall("geom")):
            if geom.get("type") == "mesh":
                body.remove(geom)
            elif body.get("name") in (*feet.ankles, *feet.toes):
                geom.set("name", f"foot_{body.get('name')}_{i}")
                geom.set("priority", "1")
    base = world.find("body")
    ET.SubElement(base, "site", name="base_imu", size="0.001")
    sensor = ET.SubElement(xml, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="base_imu")
    ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="base_imu")
    return mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))


def configure(env, motions):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from supermimic.tasks.env_cfgs import gencoord_env_cfg

    cfg = gencoord_env_cfg()
    c = env.cfg
    names = env.robot.xml_order
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=float(c.kp_xml[i]),
            damping=float(c.kd_xml[i]),
            effort_limit=float(c.torque_limits_xml[i]),
        )
        for i, name in enumerate(names)
    )
    cfg.scene.entities["robot"] = EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(env.model.qpos0[:3]),
            joint_pos=env.robot.default_standing_dof_pos,
            joint_vel={".*": 0.0},
        ),
        spec_fn=lambda: robot_spec(env),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators, soft_joint_pos_limit_factor=0.9
        ),
    )
    cfg.scene.sensors = ()
    # S17 has more simultaneous foot contacts than the G1 configuration.
    cfg.sim.mujoco.timestep = c.sim_dt
    cfg.decimation = env.substeps
    cfg.sim.mujoco.iterations = 100
    cfg.sim.mujoco.ls_iterations = 50
    cfg.sim.nconmax = 100
    cfg.sim.njmax = 500
    cfg.actions["joint_pos"].scale = {
        name: float(0.25 * c.torque_limits_xml[i] / c.kp_xml[i])
        for i, name in enumerate(names)
    }
    cmd = cfg.commands["motion"]
    cmd.anchor_body_name = "base_link"
    cmd.body_names = (
        "base_link",
        "leg_l2_link",
        "leg_l4_link",
        "leg_l6_link",
        "leg_r2_link",
        "leg_r4_link",
        "leg_r6_link",
        "waist_yaw_link",
        "zarm_l2_link",
        "zarm_l4_link",
        "zarm_r2_link",
        "zarm_r4_link",
    )
    cmd.motion_file = motions
    cmd.sampling_mode = "external"
    cfg.viewer.body_name = cmd.anchor_body_name
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"foot_.*"
    cfg.events["base_com"].params["asset_cfg"].body_names = (cmd.anchor_body_name,)
    return cfg


def export_clips(env, out, split="train"):
    files = []
    out.mkdir(parents=True, exist_ok=True)
    for clip in env.clips:
        if clip.split != split:
            continue
        path = out / f"{clip.name}.npz"
        q, v = clip.q, clip.v
        # mj_differentiatePos gives local free-joint angular velocity. mjlab uses world axes.
        omega = Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply(v[:, 3:6])
        np.savez(
            path,
            root_pos_w=q[:, :3],
            root_quat_w=q[:, 3:7],
            root_lin_vel_w=v[:, :3],
            root_ang_vel_w=omega,
            joint_pos=q[:, 7:],
            joint_vel=v[:, 6:],
            joint_names=env.robot.xml_order,
            fps=env.hz,
        )
        files.append(str(path.resolve()))
    return files


def main():
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_BASE_URL"] = "http://127.0.0.1:1"
    import torch
    from supermimic.runners.supermimic_runner import (
        SuperMimicRunner,
        SuperMimicRunnerCfg,
    )
    from supermimic.scripts.train_utils import create_env, setup_device

    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=61)
    parser.add_argument("--horizon", type=int, choices=(8, 16, 32), default=16)
    args = parser.parse_args()
    if args.iterations < 11:
        parser.error("Need at least 11 iterations for replay and the first update")
    device = setup_device("cuda:0")
    env = Tracking(args.batch)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = configure(env, export_clips(env, out / "motions"))
    runner = SuperMimicRunnerCfg(
        max_iterations=args.iterations, save_interval=args.iterations - 1
    )
    # Preserve the upstream 1:2 WM/policy batch ratio and 0.4 updates per step.
    num_envs = 256
    runner.wm.batch_size = num_envs // 2
    runner.policy.batch_size = num_envs
    runner.policy.horizon = args.horizon
    cfg.seed = 42
    sim = create_env(cfg, num_envs, device)
    if sim.num_actions != len(env.robot.xml_order) or not np.isclose(
        sim.unwrapped.step_dt, 1 / env.hz
    ):
        raise ValueError("S17 action dimension or reference frequency mismatch")
    upstream = Path("reference/third_party/control_and_rl")
    manifest = {
        "upstream": {
            name: (upstream / name / ".upstream-source").read_text().splitlines()
            for name in ("supermimic", "mjlab_research")
        },
        "batch": str(args.batch),
        "fingerprint": env.fingerprint,
        "split": {clip.name: clip.split for clip in env.clips},
        "runner_cfg": asdict(runner),
        "num_envs": num_envs,
        "seed": cfg.seed,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "sim_dt": env.cfg.sim_dt,
        "decimation": cfg.decimation,
    }
    (out / "input.json").write_text(json.dumps(manifest, indent=2))
    os.chdir(out)
    SuperMimicRunner(
        env=sim,
        cfg=runner,
        task_id="SuperMimic-GenCoord-S17",
        registry_name=None,
        device=device,
    ).run()

    def finite(obj):
        if isinstance(obj, dict):
            return all(finite(v) for v in obj.values())
        return not torch.is_tensor(obj) or bool(torch.isfinite(obj).all())

    for name in ("actor", "world_model", "critic"):
        (checkpoint,) = out.glob(f"logs/*/*/{name}.pt")
        if not finite(torch.load(checkpoint, map_location="cpu", weights_only=True)):
            raise FloatingPointError(f"Invalid {name} checkpoint: {checkpoint}")
    (out / "completed.json").write_text(
        json.dumps(
            {
                "iterations": args.iterations,
                "transitions": args.iterations * num_envs,
                "peak_torch_bytes": torch.cuda.max_memory_allocated(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
