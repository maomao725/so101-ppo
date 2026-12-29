"""从本地初训模型导出权重，并在动态观测上对照 SB3。"""
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

from deployment.actor import forward
from envs.reach import Reach

torch.set_num_threads(1)
folder = Path(sys.argv[1])
agent = PPO.load(folder / "policy.zip", device="cpu")
net = agent.policy.mlp_extractor.policy_net
weights = {}
for i, layer in enumerate([net[0], net[2], agent.policy.action_net]):
    weights[f"w{i}"] = layer.weight.detach().numpy()
    weights[f"b{i}"] = layer.bias.detach().numpy()
env = Reach()
inputs, outputs = [], []
for seed in range(300000, 300020):
    obs, _ = env.reset(seed=seed)
    while True:
        a = agent.predict(obs, deterministic=True)[0]
        inputs.append(obs)
        outputs.append(a)
        obs, _, done, timeout, _ = env.step(a)
        if done or timeout:
            break
actual = np.array([forward(weights, obs) for obs in inputs])
np.testing.assert_allclose(actual, outputs, atol=1e-5, rtol=0)
print("observations", len(inputs), "max_abs", np.max(np.abs(actual - outputs)))
with (folder / "actor.npz").open("xb") as f:
    np.savez(f, **weights)
with (folder / "reference.npz").open("xb") as f:
    np.savez(f, obs=inputs, actions=outputs)
