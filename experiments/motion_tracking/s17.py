"""S17 model, motion adapter, and universal ONNX export for SuperMimic GenCoord."""

import argparse
import copy
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .tracking import Tracking

MODEL_PRESETS = {
    "compact": {
        "dynamics_hidden_dims": (512, 512, 512),
        "actor_hidden_dims": (512, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
    "medium": {
        "dynamics_hidden_dims": (1024, 1024, 1024),
        "actor_hidden_dims": (1024, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
    "upstream": {
        "dynamics_hidden_dims": (2048, 2048, 2048),
        "actor_hidden_dims": (2048, 1024, 512, 256),
        "critic_hidden_dims": (256, 128),
    },
}

# Three parallel sole capsules matching biped_s17.xml footprint:
# x in [-0.053, +0.151], y in [-0.0415, +0.0415], bottom z = -0.040 (radius 0.005 at z=-0.035).
_FOOT_CAPSULES = (
    ("-0.048 -0.0365 -0.035 0.146 -0.0365 -0.035", "0.005"),
    ("-0.048 0.0 -0.035 0.146 0.0 -0.035", "0.005"),
    ("-0.048 0.0365 -0.035 0.146 0.0365 -0.035", "0.005"),
)


def robot_spec(env):
    # mjlab owns the ground, position actuators and scene. Keep the S17 inertias
    # and clean primitive collisions; replace redundant coplanar foot/cylinder
    # primitives that cause FP32 Cholesky NaNs in MuJoCo-Warp.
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
        bname = body.get("name")
        for geom in list(body.findall("geom")):
            if geom.get("type") == "mesh":
                body.remove(geom)
            elif bname in (*feet.ankles, *feet.toes):
                body.remove(geom)
            else:
                if geom.get("type") == "cylinder":
                    geom.set("type", "capsule")
                # Drop tiny nested hand sphere redundant with the 3 cm palm sphere.
                if (
                    bname in feet.forearms
                    and geom.get("type") == "sphere"
                    and geom.get("size") == "0.005"
                ):
                    body.remove(geom)
                    continue
                geom.set("contype", "0")
                geom.set("conaffinity", "1")
                geom.set("condim", "1")
                geom.set("priority", "0")
        if bname in feet.ankles:
            for i, (fromto, radius) in enumerate(_FOOT_CAPSULES):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"foot_{bname}_{i}",
                    type="capsule",
                    fromto=fromto,
                    size=radius,
                    contype="0",
                    conaffinity="1",
                    condim="3",
                    priority="1",
                    friction="0.6",
                )
    base = world.find("body")
    ET.SubElement(base, "site", name="base_imu", size="0.001")
    sensor = ET.SubElement(xml, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_ang_vel", site="base_imu")
    ET.SubElement(sensor, "velocimeter", name="imu_lin_vel", site="base_imu")
    return mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))


def compute_action_scale(env, mult=0.5, min_scale=0.25, max_scale=0.55):
    c = env.cfg
    return {
        name: float(
            np.clip(mult * c.torque_limits_xml[i] / c.kp_xml[i], min_scale, max_scale)
        )
        for i, name in enumerate(env.robot.xml_order)
    }


def configure(env, motions, *, action_scale=None, solver_iters=20):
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
    cfg.sim.mujoco.timestep = c.sim_dt
    cfg.decimation = env.substeps
    cfg.sim.mujoco.iterations = solver_iters
    cfg.sim.mujoco.ls_iterations = max(solver_iters, 40)
    cfg.sim.nconmax = 48
    cfg.sim.njmax = 256
    cfg.actions["joint_pos"].scale = (
        action_scale if action_scale is not None else compute_action_scale(env)
    )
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


def export_universal_onnx(actor, env, action_scale, runner_cfg, out_dir: Path):
    """Export a motion-agnostic ONNX policy (history + actor_goal -> action) and metadata."""
    import torch
    import torch.nn as nn
    from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES

    class _UniversalMotionPolicy(nn.Module):
        def __init__(self, src_actor):
            super().__init__()
            self.obs_normalizer = copy.deepcopy(src_actor.obs_normalizer).cpu().eval()
            self.goal_normalizer = (
                copy.deepcopy(src_actor.goal_normalizers["motion"]).cpu().eval()
            )
            self.encoder = copy.deepcopy(src_actor.encoders["motion"]).cpu().eval()
            self.decoder = copy.deepcopy(src_actor.decoder).cpu().eval()
            self.history_length = int(src_actor.history_length)
            self.obs_dim = int(src_actor.obs_dim)
            self.hist_size = self.history_length * self.obs_dim

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            history = obs[:, : self.hist_size].reshape(
                -1, self.history_length, self.obs_dim
            )
            goal = obs[:, self.hist_size :]
            history_n = self.obs_normalizer(history).reshape(-1, self.hist_size)
            z = torch.tanh(self.encoder(self.goal_normalizer(goal)))
            return self.decoder(torch.cat([z, history_n], dim=-1))

    wrapper = _UniversalMotionPolicy(actor).eval()
    goal_dim = next(ts for ts in actor.task_specs if ts.name == "motion").goal_dim
    input_dim = wrapper.hist_size + goal_dim
    onnx_path = out_dir / "policy.onnx"
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, input_dim, dtype=torch.float32),),
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={},
        dynamo=False,
    )
    names = list(env.robot.xml_order)
    meta = {
        "schema_version": 1,
        "format": "supermimic_gencoord_universal",
        "robot": env.cfg.robot,
        "joint_names": names,
        "default_joint_pos": [float(env.robot.default_standing_dof_pos[k]) for k in names],
        "action_scale": [float(action_scale[k]) for k in names],
        "kp_xml": [float(x) for x in env.cfg.kp_xml],
        "kd_xml": [float(x) for x in env.cfg.kd_xml],
        "torque_limits_xml": [float(x) for x in env.cfg.torque_limits_xml],
        "control_freq_hz": float(env.hz),
        "sim_dt": float(env.cfg.sim_dt),
        "actor_obs": str(runner_cfg.actor_obs),
        "history_length": int(runner_cfg.history_length),
        "obs_dim": int(wrapper.obs_dim),
        "goal_dim": int(goal_dim),
        "num_goal_frames": int(NUM_GOAL_FRAMES),
        "goal_frame_stride": int(GOAL_FRAME_STRIDE),
        "action_dim": len(names),
        "onnx_file": onnx_path.name,
    }
    meta_path = out_dir / "policy_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return onnx_path, meta_path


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
    parser.add_argument("--iterations", type=int, default=1501)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--horizon", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument(
        "--actor-obs", choices=("proprio", "rep_state"), default="proprio"
    )
    parser.add_argument("--history-length", type=int, default=None)
    parser.add_argument(
        "--model-size", choices=tuple(MODEL_PRESETS), default="compact"
    )
    parser.add_argument("--action-scale-mult", type=float, default=0.5)
    parser.add_argument("--action-scale-min", type=float, default=0.25)
    parser.add_argument("--action-scale-max", type=float, default=0.55)
    parser.add_argument("--solver-iters", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 11:
        parser.error("Need at least 11 iterations for replay and the first update")
    history_length = (
        args.history_length
        if args.history_length is not None
        else (4 if args.actor_obs == "proprio" else 1)
    )
    if history_length > 1 and args.actor_obs != "proprio":
        parser.error("history_length > 1 requires --actor-obs proprio")

    device = setup_device("cuda:0")
    env = Tracking(args.batch)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    action_scale = compute_action_scale(
        env,
        mult=args.action_scale_mult,
        min_scale=args.action_scale_min,
        max_scale=args.action_scale_max,
    )
    cfg = configure(
        env,
        export_clips(env, out / "motions"),
        action_scale=action_scale,
        solver_iters=args.solver_iters,
    )
    preset = MODEL_PRESETS[args.model_size]
    runner_cfg = SuperMimicRunnerCfg(
        max_iterations=args.iterations,
        save_interval=args.iterations - 1,
        log_interval=args.log_interval,
        actor_obs=args.actor_obs,
        history_length=history_length,
        dynamics_hidden_dims=preset["dynamics_hidden_dims"],
        actor_hidden_dims=preset["actor_hidden_dims"],
        critic_hidden_dims=preset["critic_hidden_dims"],
    )
    # Preserve the upstream 1:2 WM/policy batch ratio and 0.4 updates per step.
    num_envs = args.num_envs
    runner_cfg.wm.batch_size = num_envs // 2
    runner_cfg.policy.batch_size = num_envs
    runner_cfg.policy.horizon = args.horizon
    cfg.seed = args.seed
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
        "runner_cfg": asdict(runner_cfg),
        "action_scale": action_scale,
        "solver_iters": args.solver_iters,
        "num_envs": num_envs,
        "seed": cfg.seed,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "sim_dt": env.cfg.sim_dt,
        "decimation": cfg.decimation,
    }
    (out / "input.json").write_text(json.dumps(manifest, indent=2))
    os.chdir(out)
    runner = SuperMimicRunner(
        env=sim,
        cfg=runner_cfg,
        task_id="SuperMimic-GenCoord-S17",
        registry_name=None,
        device=device,
    )
    runner.run()

    def finite(obj):
        if isinstance(obj, dict):
            return all(finite(v) for v in obj.values())
        return not torch.is_tensor(obj) or bool(torch.isfinite(obj).all())

    for name in ("actor", "world_model", "critic"):
        (checkpoint,) = out.glob(f"logs/*/*/{name}.pt")
        if not finite(torch.load(checkpoint, map_location="cpu", weights_only=True)):
            raise FloatingPointError(f"Invalid {name} checkpoint: {checkpoint}")
    onnx_path, meta_path = export_universal_onnx(
        runner.policy_learner.actor, env, action_scale, runner_cfg, out
    )
    (out / "completed.json").write_text(
        json.dumps(
            {
                "iterations": args.iterations,
                "transitions": args.iterations * num_envs,
                "peak_torch_bytes": torch.cuda.max_memory_allocated(),
                "policy_onnx": onnx_path.name,
                "policy_meta": meta_path.name,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
