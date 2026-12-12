"""S17 residual tracking. Z-up, MuJoCo wxyz, XML joints, SI units."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from video_to_movement.common import (
    load_robot_config,
    load_robot_trajectory,
    require_joint_order,
)
from video_to_movement.control import JointPDController, load_control_config

CONFIG = Path("config/robots/roban_s17")
ROBOT = CONFIG / "robot_roban_s17.yaml"
CONTROL = CONFIG / "control_roban_s17.yaml"
# Scaled state: height, world up in base frame, local linear/angular velocity, q, dq.
N = 21
STATE = 10 + 2 * N


def features(q, v):
    rotation = Rotation.from_quat(q[..., [4, 5, 6, 3]]).as_matrix()
    return np.concatenate(
        (
            (q[..., 2:3] - 0.75) * 5,
            rotation[..., 2, :],
            (v[..., :3, None] * rotation).sum(axis=-2),
            v[..., 3:6] / 4,
            q[..., 7:],
            v[..., 6:] / 8,
        ),
        axis=-1,
    ).astype(np.float32)


def reward(state, target, action, previous):
    """Shared by NumPy simulator and differentiable imagination."""
    error = (state - target) ** 2
    return (
        0.4 / (1 + 6 * error[..., :4].sum(-1))
        + 0.2 / (1 + 3 * error[..., 4:10].mean(-1))
        + 0.3 / (1 + 32 * error[..., 10 : 10 + N].mean(-1))
        + 0.1 / (1 + 4 * error[..., 10 + N :].mean(-1))
        - 0.05 * ((action - previous) ** 2).mean(-1)
        - 0.02 * (action**2).mean(-1)
    )


@dataclass
class Clip:
    name: str
    source: str
    split: str
    directory: Path
    q: np.ndarray
    v: np.ndarray
    targets: np.ndarray


class Tracking(gym.Env):
    def __init__(self, batch):
        self.cfg = c = load_control_config(CONTROL, ROBOT)
        self.robot = robot = load_robot_config(ROBOT)
        self.pd = JointPDController.from_config(c)
        self.model = m = mj.MjModel.from_xml_path(str(c.mjcf_xml))
        self.data = mj.MjData(m)
        m.opt.timestep = c.sim_dt
        rl = yaml.safe_load(CONTROL.read_text())["control"]["rl_tracker"]
        self.scale = rl["action_scale"]
        self.hz = rl["control_freq_hz"]
        self.substeps = round(1 / (self.hz * c.sim_dt))
        names = [m.joint(i).name for i in range(1, m.njnt)]
        if (
            names != robot.xml_order
            or m.nu != N
            or not np.array_equal(m.actuator_trnid[:, 0] - 1, c.xml_to_actuator_indices)
            or not np.allclose(m.actuator_gear[:, 0], 1)
            or not np.isclose(m.body_mass.sum(), robot.total_mass_kg)
            or not np.isclose(c.sim_dt, c.control_dt)
            or not np.isclose(self.substeps * c.sim_dt * self.hz, 1)
        ):
            raise ValueError(
                "Check S17 model, actuator order, mass and control periods"
            )
        digest = hashlib.sha256()
        for file in (batch, ROBOT, CONTROL, c.mjcf_xml):
            digest.update(file.read_bytes())
        self.clips = []
        for row in json.loads(batch.read_text())["runs"]:
            path = Path(row["run_dir"])
            file = path / "trajectory_opt/optimized.pkl"
            digest.update(file.read_bytes())
            t = load_robot_trajectory(file)
            source = Path(row["vision_source"]["entry_dir"]).parent.name
            require_joint_order(t, names)
            if t.fps != self.hz or len(t.root_pos) < 2 or t.robot_name != c.robot:
                raise ValueError(f"Incompatible reference: {path}")
            rot = t.root_rot if t.quat_order == "wxyz" else t.root_rot[:, [3, 0, 1, 2]]
            q = np.column_stack((t.root_pos, rot, t.dof_pos))
            v = np.empty((len(q), m.nv))
            for i in range(len(q) - 1):
                mj.mj_differentiatePos(m, v[i], 1 / self.hz, q[i], q[i + 1])
            v[-1] = v[-2]
            if t.dof_vel is not None:
                v[:, 6:] = t.dof_vel
            split = (
                "train"
                if row["physical_feasibility"]["status"] == "passed"
                else "audit"
            )
            self.clips.append(
                Clip(row["clip"], source, split, path, q, v, features(q, v))
            )
        self.fingerprint = digest.hexdigest()
        if len({x.name for x in self.clips}) != len(self.clips):
            raise ValueError("Duplicate clip")
        # Hold out whole videos separately per source, independent of batch order.
        for source in {x.source for x in self.clips}:
            group = sorted(
                (x for x in self.clips if x.split == "train" and x.source == source),
                key=lambda x: x.name,
            )
            for x in group[::-4]:
                if len(group) > 1:
                    x.split = "test"
        self.train = [x for x in self.clips if x.split == "train"]
        if not self.train:
            raise ValueError("No eligible training videos")
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N,), np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (3 * STATE + N,), np.float32
        )

    def observe(self):
        targets = self.clip.targets
        return np.concatenate(
            (
                features(self.data.qpos, self.data.qvel),
                targets[min(self.i + 1, len(targets) - 1)],
                targets[min(self.i + 10, len(targets) - 1)],
                self.prev,
            )
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            self.clip = self.train[self.np_random.integers(len(self.train))]
            self.i = int(self.np_random.integers(len(self.clip.q) - 1))
        else:
            self.clip, self.i = options["clip"], options["start"]
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.clip.q[self.i]
        self.data.qvel[:] = self.clip.v[self.i]
        self.prev = np.zeros(N, np.float32)
        mj.mj_forward(self.model, self.data)
        return self.observe(), {}

    def step(self, action):
        c, d = self.cfg, self.data
        self.i += 1
        target = self.clip.q[self.i, 7:] + self.scale * action
        velocity = self.clip.v[self.i, 6:]
        saturated = 0
        for _ in range(self.substeps):
            ctrl, mask = self.pd.compute_torques(
                d.qpos[7:], d.qvel[6:], target, velocity
            )
            d.ctrl[:] = ctrl
            saturated += mask.sum()
            mj.mj_step(self.model, d)
        obs = self.observe()
        score = reward(obs[:STATE], self.clip.targets[self.i], action, self.prev)
        self.prev = action.astype(np.float32)
        obs[-N:] = self.prev
        fallen = d.qpos[2] < c.fall_min_base_height_m or obs[3] < np.cos(
            c.fall_max_roll_pitch_rad
        )
        return (
            obs,
            float(score),
            bool(fallen),
            self.i == len(self.clip.q) - 1,
            {"saturation": float(saturated) / (N * self.substeps)},
        )
