"""独立复算配对目标、每步误差、首次连续达标及汇总。"""
import csv
from itertools import groupby
from pathlib import Path
import sys

import numpy as np


def audit(path):
    meta = path / "threshold_mm.txt"
    threshold = int(meta.read_text()) if meta.exists() else 10
    with (path / "episodes.csv").open() as f, (path / "trace.csv").open() as t:
        rows = list(csv.DictReader(f))
        groups = groupby(csv.DictReader(t), key=lambda r: r["seed"])
        assert len(rows) == 100
        for i, (ep, (seed, steps)) in enumerate(zip(rows, groups, strict=True)):
            assert seed == ep["seed"] == str(int(rows[0]["seed"]) + i)
            xyz = np.array([float(ep[k + "_m"]) for k in "xyz"])
            hold = 0
            for n, step in enumerate(steps, 1):
                assert n <= 250 and hold < 25 and int(step["step"]) == n
                tip = [float(step["tip_" + k]) for k in "xyz"]
                mm = np.linalg.norm(xyz - tip) * 1000
                hold = hold + 1 if mm <= threshold else 0
                assert abs(mm - float(step["mm"])) < 1e-8 and hold == int(step["hold"])
            assert hold == 25 or n == 250
            assert ep["result"] == ("success" if hold == 25 else "timeout")
            assert abs(mm - float(ep["final_mm"])) < 1e-8
            assert abs(n * 0.02 - float(ep["sim_s"])) < 1e-8
    errors = [float(r["final_mm"]) for r in rows]
    print(path.name, "success", sum(r["result"] == "success" for r in rows),
          "mean_mm", np.mean(errors), "p95_mm", np.percentile(errors, 95),
          "mean_s", np.mean([float(r["sim_s"]) for r in rows]))
    return threshold, [(r["seed"], r["x_m"], r["y_m"], r["z_m"]) for r in rows]


if not __debug__:
    raise RuntimeError("请关闭 Python 优化选项以执行断言")
assert audit(Path(sys.argv[1])) == audit(Path(sys.argv[2]))
print("配对目标和每步轨迹核验通过")
