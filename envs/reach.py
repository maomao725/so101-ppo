"""SO101 前三轴到点实验。仅操作 MuJoCo，运行目录为 so101-ppo。"""
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / ("assets/SO-ARM100/Simulation/SO101/scene.xml")
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex")
SPAN = np.array([0.5, 0.3, 0.3])


def vector(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("需要三个有限数值")
    return x


class Reach(gym.Env):
    def __init__(self, threshold_mm=10, dense=False):
        self.dense = dense
        self.threshold = threshold_mm / 1000
        self.m = m = mj.MjModel.from_xml_path(str(SCENE))
        self.d, self.probe = mj.MjData(m), mj.MjData(m)
        ids = [m.joint(n).id for n in NAMES]
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.u = [m.actuator(n).id for n in NAMES]
        self.tip = m.site("gripperframe").id
        self.low, self.high = m.jnt_range[ids].T.copy()
        self.low = np.maximum(self.low, m.actuator_ctrlrange[self.u, 0])
        self.high = np.minimum(self.high, m.actuator_ctrlrange[self.u, 1])
        self.substeps = round(0.02 / m.opt.timestep)
        self.dt = self.substeps * m.opt.timestep
        self.delta = 0.8 * self.dt
        self.action_space = gym.spaces.Box(-1., 1., (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (15,), np.float32)

    def fk(self, angles):
        angles = vector(angles)
        if np.any((angles < self.low) | (angles > self.high)):
            raise ValueError("关节越界")
        self.probe.qpos[self.q] = angles
        mj.mj_forward(self.m, self.probe)
        return self.probe.site_xpos[self.tip].copy()

    def ik(self, goal):
        # 沿用 ik_demo.py 的阻尼最小二乘，求解状态与动力学隔离。
        goal = vector(goal)
        q = np.zeros(3)
        jac = np.zeros((3, self.m.nv))
        for _ in range(201):
            err = goal - self.fk(q)
            if np.linalg.norm(err) < 0.001:
                return q
            mj.mj_jacSite(self.m, self.probe, jac, None, self.tip)
            j = jac[:, self.v]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.03**2 * np.eye(3), err)
            q = np.clip(q + dq.clip(-0.1, 0.1), self.low, self.high)
        raise ValueError("IK 未收敛")

    def observe(self):
        self.err = self.goal - self.d.site_xpos[self.tip]
        self.dist = float(np.linalg.norm(self.err))
        return np.concatenate((self.d.qpos[self.q], self.d.qvel[self.v] / 3,
                               self.goal, self.err * 20, self.d.ctrl[self.u])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mj.mj_resetData(self.m, self.d)
        mj.mj_forward(self.m, self.d)
        self.goal = self.fk(self.np_random.uniform(-SPAN, SPAN))
        self.steps = self.hold = 0
        return self.observe(), {}

    def step(self, action):
        a = vector(action).clip(-1, 1)
        old = self.dist
        cmd = self.d.ctrl[self.u] + self.delta * a
        self.d.ctrl[self.u] = np.clip(cmd, self.low, self.high)
        mj.mj_step(self.m, self.d, nstep=self.substeps)
        mj.mj_forward(self.m, self.d)
        obs = self.observe()
        self.steps += 1
        self.hold = self.hold + 1 if self.dist <= self.threshold else 0
        success = self.hold >= 25
        reward = 150 * (old - self.dist) - 4 * self.dist + 0.25 * (self.hold > 0) + 3 * success
        if self.dense:
            # 近目标时继续区分毫米级误差，鼓励减小末端抖动。
            reward += 0.5 * np.exp(-self.dist / 0.006) - 0.02 * (a @ a)
        return obs, reward, success, self.steps >= 250 and not success, {}
