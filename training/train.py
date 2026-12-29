"""单种子初训，输出目录必须不存在。"""
import argparse
from pathlib import Path
import shutil

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure

from envs.reach import Reach

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--mm", type=int, choices=[3, 10], default=10)
parser.add_argument("--dense", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=100000)
args = parser.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=False)
(out / "config.txt").write_text(str(args))
shutil.copy(__file__, out)
shutil.copy(Path(__file__).resolve().parents[1] / "envs/reach.py", out)
torch.set_num_threads(1)
env = Reach(args.mm, dense=args.dense)
check_env(env)
print("check_env OK", env.dt, flush=True)
agent = PPO("MlpPolicy", env, seed=args.seed, device="cpu", n_steps=1024,
            batch_size=64, n_epochs=6, policy_kwargs={"log_std_init": -0.7})
agent.set_logger(configure(str(out), ["csv"]))
agent.learn(args.steps)
agent.save(out / "policy")
print("trained", agent.num_timesteps)
