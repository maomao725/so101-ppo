
from pathlib import Path

import mujoco
import numpy as np

# 加载模型
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "assets/SO-ARM100/Simulation/SO101/scene.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# 五个运动关节
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
]

def forward_kinematics(angles_deg):
    """输入五个关节角度（度），返回末端世界坐标（米）。"""

    for name, angle in zip(joint_names, angles_deg):
        joint_id = model.joint(name).id
        qpos_id = model.jnt_qposadr[joint_id]

        data.qpos[qpos_id] = np.deg2rad(angle)

    # 更新运动学计算
    mujoco.mj_forward(model, data)

    # 读取夹爪末端参考点的位置
    return data.site("gripperframe").xpos.copy()


# 测试两组关节角度
q1 = [0, 0, 0, 0, 0]
q2 = [30, 20, -10, 0, 0]

p1 = forward_kinematics(q1)
p2 = forward_kinematics(q2)

print("第一组关节角度:", q1)
print("末端位置(m):", p1)

print("第二组关节角度:", q2)
print("末端位置(m):", p2)

print("末端移动距离(cm):",
      np.linalg.norm(p2 - p1) * 100)
