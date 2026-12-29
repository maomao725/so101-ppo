"""对相同目标重新积分，保存所有轨迹及超时样本。"""
import csv
import argparse
from pathlib import Path

import numpy as np

from envs.reach import Reach
from deployment.actor import centered, forward


def evaluate(out, predict, start, count, threshold_mm):
    env = Reach(threshold_mm)
    (out / "threshold_mm.txt").write_text(str(threshold_mm))
    with (out / "episodes.csv").open("x") as f, (out / "trace.csv").open("x") as t:
        episodes, trace = csv.writer(f), csv.writer(t)
        episodes.writerow("seed x_m y_m z_m result final_mm sim_s".split())
        trace.writerow("seed step cmd0 cmd1 cmd2 q0 q1 q2 tip_x tip_y tip_z mm hold".split())
        errors, times, results = [], [], []
        for seed in range(start, start + count):
            obs, _ = env.reset(seed=seed)
            try:
                target = env.ik(env.goal) if predict is None else None
            except ValueError:
                status = "ik_failed"
            else:
                while True:
                    a = ((target - env.d.ctrl[env.u]) / env.delta
                         if predict is None else predict(obs))
                    obs, _, success, timeout, _ = env.step(a)
                    trace.writerow([seed, env.steps, *env.d.ctrl[env.u], *env.d.qpos[env.q],
                                    *env.d.site_xpos[env.tip], env.dist * 1000, env.hold])
                    if success or timeout:
                        status = "success" if success else "timeout"
                        break
            results.append(status)
            errors.append(env.dist * 1000)
            times.append(env.d.time)
            episodes.writerow([seed, *env.goal, status, errors[-1], times[-1]])
        print(out.name, count, {k: results.count(k) for k in sorted(set(results))},
              "mean_mm", np.mean(errors), "p95_mm", np.percentile(errors, 95),
              "mean_sim_s", np.mean(times), "worst_seed", start + np.argmax(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("policy", nargs="?")
    parser.add_argument("--mm", type=int, choices=[3, 10], default=10)
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--start", type=int, default=200000)
    args = parser.parse_args()
    out = args.out
    predict = None
    if args.center and not args.policy:
        parser.error("--center 需要提供策略")
    if args.policy and args.policy.endswith(".npz"):
        with np.load(args.policy) as data:
            weights = dict(data)
        def predict(obs):
            return forward(weights, obs)
    elif args.policy:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        agent = PPO.load(args.policy, device="cpu")
        def predict(obs):
            return agent.predict(obs, deterministic=True)[0]
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.txt").write_text(str(args))
    controller = (lambda obs: centered(predict, obs)) if args.center else predict
    evaluate(out, controller, args.start, 100, args.mm)
