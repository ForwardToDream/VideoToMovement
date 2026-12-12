"""Online residual dynamics and short policy gradients through imagined states."""

import numpy as np
import torch
from torch import nn

from .tracking import STATE, N, reward


def mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, outputs),
    )


def train_world(env, steps, seed, out):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    policy = nn.Sequential(mlp(len(obs), N), nn.Tanh())
    dynamics = mlp(2 * STATE + N, STATE)
    actor_opt = torch.optim.Adam(policy.parameters(), lr=0.0003)
    model_opt = torch.optim.Adam(dynamics.parameters(), lr=0.001)
    # Estimate scaled state increments. Only the next target enters the PD loop.
    scale = torch.tensor([0.1] + [0.05] * 3 + [0.25] * 6 + [0.08] * N + [0.2] * N)
    horizon = 5
    capacity = min(steps, 32768)
    inputs = torch.empty(capacity, len(obs))
    actions = torch.empty(capacity, N)
    outcomes = torch.empty(capacity, STATE)
    episodes = torch.empty(capacity, dtype=torch.long)
    episode = 0

    def predict(state, target, action):
        return state + dynamics(torch.cat((state, target, action), -1)) * scale

    for t in range(steps):
        idx = t % capacity
        inputs[idx] = torch.from_numpy(obs)
        episodes[idx] = episode
        with torch.no_grad():
            action = policy(inputs[idx]).numpy()
        action = np.clip(action + rng.normal(0, 0.22, N), -1, 1).astype(np.float32)
        obs, _, fell, end, _ = env.step(action)
        actions[idx] = torch.from_numpy(action)
        outcomes[idx] = torch.from_numpy(obs[:STATE])
        if fell or end:
            episode += 1
            obs, _ = env.reset()
        if t < 511 or (t + 1) % 4:
            continue
        size = min(t + 1, capacity)
        batch = torch.randint(size, (128,))
        data = inputs[batch]
        pred = predict(data[:, :STATE], data[:, STATE : 2 * STATE], actions[batch])
        loss = (((pred - outcomes[batch]) / scale) ** 2).mean()
        model_opt.zero_grad()
        loss.backward()
        model_opt.step()

        if t < 2047 or (t + 1) % 8:
            continue
        # Real consecutive reference windows. Never cross episode or buffer boundaries.
        start = torch.randint(t + 1 - size, t + 2 - horizon, (128,))
        start = start[
            episodes[start % capacity] == episodes[(start + horizon - 1) % capacity]
        ]
        if not len(start):
            continue
        state = inputs[start % capacity, :STATE]
        prev = inputs[start % capacity, -N:]
        dynamics.requires_grad_(False)
        objective = 0
        for j in range(horizon):
            ref = inputs[(start + j) % capacity, STATE : 3 * STATE]
            action = policy(torch.cat((state, ref, prev), -1))
            state = predict(state, ref[:, :STATE], action)
            objective = objective + reward(state, ref[:, :STATE], action, prev).mean()
            prev = action
        actor_opt.zero_grad()
        (-objective / horizon).backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        actor_opt.step()
        dynamics.requires_grad_(True)
    torch.save(dynamics.state_dict(), out / "dynamics.pt")
    return policy
