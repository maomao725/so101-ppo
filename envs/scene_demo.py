from pathlib import Path
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "assets/SO-ARM100/Simulation/SO101/scene_obstacle.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

# 获取目标点 ID
target_id = model.site("target").id

# 获取障碍物 ID
obstacle_id = model.geom("obstacle").id

print("目标坐标:", data.site_xpos[target_id])
print("障碍物坐标:", data.geom_xpos[obstacle_id])

mujoco.viewer.launch(model, data)
