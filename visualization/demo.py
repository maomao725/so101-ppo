"""SO101 交互仿真。使用 WSLg 和 MuJoCo 离屏渲染。"""
import sys
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

from deployment.actor import forward, centered
from envs.reach import Reach, SPAN, vector

MODES = ("PPO 3 mm", "PPO + correction", "PPO original", "IK")


class Demo:
    def __init__(self, root):
        self.root = root
        root.title("SO101   /   XYZ simulation")
        self.font = ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", 17)
        self.e = Reach(3)
        self.weights = {}
        for name in ("pilot01", "strict42"):
            with np.load(Path(__file__).resolve().parents[1] / "runs" / name / "actor.npz") as f:
                self.weights[name] = dict(f)
        self.renderer = mj.Renderer(self.e.m, 480, 640)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = [0.2, 0, 0.16]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.83, 118, -24
        self.image = tk.Label(root, bd=0)
        self.image.grid(row=0, column=0)
        panel = ttk.Frame(root, padding=18)
        panel.grid(row=0, column=1, sticky="ns")
        ttk.Label(panel, text="SO101   /   XYZ", font=("Sans", 17, "bold")).pack(anchor="w")
        ttk.Label(panel, text="Base frame (cm)", padding=(0, 8)).pack(anchor="w")
        self.entries = []
        for axis, default in zip("XYZ", ("34.5", "4.8", "31.2")):
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=axis, width=3).pack(side="left")
            box = ttk.Entry(row, width=16)
            box.insert(0, default)
            box.pack(side="left")
            self.entries.append(box)
        self.mode = ttk.Combobox(panel, values=MODES, state="readonly", width=18)
        self.mode.current(0)
        self.mode.pack(pady=10)
        ttk.Button(panel, text="Run / Restart", command=self.start).pack(fill="x")
        ttk.Button(panel, text="Stop", command=self.stop).pack(fill="x", pady=4)
        ttk.Label(panel, text="Green: target\nOrange: tip").pack(anchor="w")
        self.status = ttk.Label(panel, wraplength=205, foreground="#075e63")
        self.status.pack(anchor="w", pady=8)
        self.timer = None
        self.prepare()
        self.draw("准备就绪")

    def prepare(self):
        goal = vector([float(b.get()) for b in self.entries]) / 100
        e = self.e
        # IK 只用于预检目标范围，PPO 不接收求解结果。
        self.target = e.ik(goal)
        if np.any(abs(self.target) > SPAN + 0.01):
            raise ValueError("目标超出演示范围，请试 34.5, 4.8, 31.2 cm")
        self.active = self.mode.current()
        e.reset(seed=0)
        e.goal = goal
        self.obs = e.observe()

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
            self.draw("已停止")

    def start(self):
        self.stop()
        try:
            self.prepare()
        except ValueError:
            self.status.configure(text="Invalid or out of range.\nTry 34.5, 4.8, 31.2 cm")
            return
        self.tick()

    def predict(self, obs):
        return forward(self.weights["strict42" if self.active == 0 else "pilot01"], obs)

    def tick(self):
        self.timer = None
        e = self.e
        if self.active == 3:
            action = (self.target - e.d.ctrl[e.u]) / e.delta
        elif self.active == 1:
            action = centered(self.predict, self.obs)
        else:
            action = self.predict(self.obs)
        self.obs, _, done, timeout, _ = e.step(action)
        self.draw("达标" if done else "超时" if timeout else "运动中")
        if not (done or timeout):
            self.timer = self.root.after(20, self.tick)

    def draw(self, state):
        e = self.e
        self.renderer.update_scene(e.d, camera=self.cam)
        scene = self.renderer.scene
        for pos, color in [(e.goal, [0.1, 1, 0.4, 0.65]),
                           (e.d.site_xpos[e.tip], [1, 0.4, 0.05, 1])]:
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.009 if pos is e.goal else 0.005),
                            pos, np.eye(3).ravel(), np.array(color, dtype=np.float32))
            scene.ngeom += 1
        self.frame = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(self.frame)
        draw.rectangle((0, 430, 640, 480), fill="#132a40")
        draw.text((16, 443), f"{state}    误差 {e.dist*1000:.3f} mm    连续达标 {e.hold}/25    仿真 {e.d.time:.2f} s",
                  font=self.font, fill="white")
        self.photo = ImageTk.PhotoImage(self.frame)
        self.image.configure(image=self.photo)
        self.status.configure(text=f"{MODES[self.active]}\n3 mm / 25 samples")


if __name__ == "__main__":
    root = tk.Tk()
    app = Demo(root)
    try:
        if "--check" in sys.argv:
            root.withdraw()
            root.update_idletasks()
            if "--preview" in sys.argv:
                app.frame.save(Path(__file__).with_name("preview.png"))
            for index in range(len(MODES)):
                app.mode.current(index)
                app.start()
                app.stop()
                assert app.e.steps == 1
                app.start()
                while app.timer is not None:
                    root.after_cancel(app.timer)
                    app.tick()
                print(MODES[index], app.e.steps, app.e.hold, app.e.dist * 1000)
                assert app.e.hold == 25 or app.e.steps == 250
            app.entries[0].insert(0, "99")
            app.start()
            assert app.timer is None
            print("GUI OK")
        else:
            root.mainloop()
    finally:
        app.renderer.close()
