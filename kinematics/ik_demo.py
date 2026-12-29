
from pathlib import Path

import mujoco
import numpy as np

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

print("\n求解结果:")
print("求解成功:", distance < tolerance)
print("目标位置(cm):", target * 100)
print("求解位置(cm):", current * 100)
print("关节角度(度):", np.rad2deg(data.qpos[qpos_ids]))
print("最终误差(mm):", distance * 1000)
