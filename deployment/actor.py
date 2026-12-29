"""仅做离线前向，不连接执行器。"""
import numpy as np


def forward(weights, observation):
    x = np.asarray(observation, dtype=np.float32)
    if x.shape not in ((15,),) and not (x.ndim == 2 and x.shape[1] == 15):
        raise ValueError("观测应为 15 维向量或其批次")
    if not np.isfinite(x).all():
        raise ValueError("非有限观测")
    for i in range(3):
        x = x @ weights[f"w{i}"].T + weights[f"b{i}"]
        if i < 2:
            x = np.tanh(x)
    return x.clip(-1, 1)


def centered(predict, obs):
    """试验性输出校正：扣除相同姿态在静止、零误差时的策略输出。"""
    reference = obs.copy()
    reference[3:6] = 0
    reference[6:9] -= obs[9:12] / 20
    reference[9:12] = 0
    return np.clip(predict(obs) - predict(reference), -1, 1)
