
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

# 1. 加载机械臂模型
model_path = (
    Path(__file__).resolve().parent
    / "assets/SO-ARM100/Simulation/SO101/scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

# 2. 打印关节信息
print("关节数量:", model.njnt)
print("执行器数量:", model.nu)

for i in range(model.nu):
    print(i, model.actuator(i).name)

# 3. 获取底座执行器编号
motor_id = model.actuator("shoulder_pan").id

# 4. 启动可视化环境
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        start = time.monotonic()

        # 控制底座在约 ±20° 范围内往复旋转
        target = np.deg2rad(20) * np.sin(data.time)

        data.ctrl[motor_id] = np.clip(
            target,
            *model.actuator_ctrlrange[motor_id]
        )

        # 推进一步物理仿真
        mujoco.mj_step(model, data)

        # 更新可视化界面
        viewer.sync()

        remaining = model.opt.timestep
        remaining -= time.monotonic() - start

        if remaining > 0:
            time.sleep(remaining)
