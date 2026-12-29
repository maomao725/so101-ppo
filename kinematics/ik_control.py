
from pathlib import Path

import mujoco
import numpy as np
import time
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "assets/SO-ARM100/Simulation/SO101/scene.xml"  # 导入场景

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# 先控制三个关节，固定腕部和夹爪
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex"
]

joint_ids = [model.joint(name).id for name in joint_names]
qpos_ids = model.jnt_qposadr[joint_ids]
dof_ids = model.jnt_dofadr[joint_ids]

site_id = model.site("gripperframe").id

# 获取关节限制
lower = model.jnt_range[joint_ids, 0]
upper = model.jnt_range[joint_ids, 1]

# 使用上一轮 FK 实验中的末端坐标
target = np.array([0.37173129, -0.19221059, 0.15906973])

max_iter = 200
tolerance = 0.001  # 1 mm
damping = 0.03


for i in range(max_iter + 1):

    # 1. 计算当前末端位置
    mujoco.mj_forward(model, data)
    current = data.site("gripperframe").xpos.copy()

    # 2. 计算位置误差
    error = target - current
    distance = np.linalg.norm(error)

    if i % 10 == 0:
        print(f"迭代 {i}: 误差 {distance * 1000:.3f} mm")

    # 3. 判断是否到达目标
    if distance < tolerance or i == max_iter:
        break

    # 4. 计算雅可比矩阵
    jacp = np.zeros((3, model.nv))

    mujoco.mj_jacSite(
        model, data, jacp, None, site_id
    )

    J = jacp[:, dof_ids]

    # 5. 阻尼最小二乘法求关节角度增量
    delta_q = J.T @ np.linalg.solve(
        J @ J.T + damping**2 * np.eye(3),
        error
    )

    # 6. 限制单次角度变化
    delta_q = np.clip(delta_q, -0.1, 0.1)

    # 7. 更新关节角度并限制关节范围
    data.qpos[qpos_ids] = np.clip(
        data.qpos[qpos_ids] + delta_q,
        lower,
        upper
    )

# 如果 IK 求解失败，不执行运动
if distance >= tolerance:
    raise RuntimeError("IK 求解失败")

# 保存 IK 求出的目标关节角度
target_q = data.qpos[qpos_ids].copy()

# 创建独立的仿真状态，从初始姿态开始
sim_data = mujoco.MjData(model)
mujoco.mj_forward(model, sim_data)

# 获取执行器编号
actuator_ids = [
    model.actuator(name).id
    for name in joint_names
]

# 初始化关节指令
cmd = sim_data.qpos[qpos_ids].copy()

# 设置控制周期，约 50 Hz
steps = max(1, round(0.02 / model.opt.timestep))
control_dt = steps * model.opt.timestep

max_speed = 0.8  # rad/s

with mujoco.viewer.launch_passive(model, sim_data) as viewer:

    while viewer.is_running():

        start = time.monotonic()

        # 逐步接近 IK 求出的目标角度
        cmd += np.clip(
            target_q - cmd,
            -max_speed * control_dt,
            max_speed * control_dt
        )

        # 向执行器发送位置指令
        sim_data.ctrl[actuator_ids] = cmd

        # 推进物理仿真
        for _ in range(steps):
            mujoco.mj_step(model, sim_data)

        # 获取当前末端坐标
        mujoco.mj_forward(model, sim_data)

        actual = sim_data.site("gripperframe").xpos.copy()

        # 实际定位误差
        error = np.linalg.norm(target - actual)

        print(
            f"\r定位误差: {error * 1000:.2f} mm",
            end="",
            flush=True
        )

        viewer.sync()

        # 维持控制周期
        elapsed = time.monotonic() - start
        if elapsed < control_dt:
            time.sleep(control_dt - elapsed)

