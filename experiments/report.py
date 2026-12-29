"""从已核验的配对实验生成图表与运行清单。"""
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

base = Path(__file__).resolve().parents[1]
runs = base / "runs"
font = "/mnt/c/Windows/Fonts/msyh.ttc"
font_manager.fontManager.addfont(font)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
fig.suptitle("SO101 三轴仿真    /    3 mm 内连续保持 25 次", fontsize=16)
colors = ["#08675f", "#2f60ad", "#cd623d"]
for seed, color in zip([42, 43, 44], colors):
    with (runs / f"strict{seed}/progress.csv").open() as f:
        rows = list(csv.DictReader(f))
    ax.plot([float(r["time/total_timesteps"]) / 1000 for r in rows],
            [float(r["rollout/ep_rew_mean"]) for r in rows],
            label=f"种子 {seed}", color=color)
ax.set(title="严格判据 PPO 训练曲线", xlabel="训练步数（千步）", ylabel="近期回合平均奖励")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
labels = ["IK", "原始 PPO", "严格 PPO 42", "严格 PPO 43", "严格 PPO 44", "输出校正"]
for i, name in enumerate(["ik", "raw", "strict42", "strict43", "strict44", "center"]):
    with (runs / f"test_{name}/episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    mm = np.array([float(r["final_mm"]) for r in rows])
    hits = sum(r["result"] == "success" for r in rows)
    labels[i] += f"   {hits}/100"
    bx.barh(i, mm.mean(), color="#2f60ad" if i in (2, 3, 4) else "#08675f")
    bx.text(mm.mean() + 0.08, i, f"{mm.mean():.3f}", va="center")
bx.set(yticks=range(6), yticklabels=labels, xlim=(0, bx.get_xlim()[1]*1.17),
       title="新目标测试  ·  达标次数与平均终点误差", xlabel="平均终点误差（mm，含超时）")
bx.invert_yaxis()
fig.savefig(base / "results.png", dpi=140)
files = [*base.glob("*/*.py"), *runs.glob("*/actor.npz"), *runs.glob("*/policy.zip"),
         *runs.glob("*/episodes.csv"), *runs.glob("*/trace.csv")]
with (base / "sha256.txt").open("w") as f:
    for path in sorted(files):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(base), file=f)
