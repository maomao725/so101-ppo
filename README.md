# SO101 PPO

Three-axis reaching with MuJoCo, PPO and a damped least-squares IK baseline.
The SO101 model is pinned to the upstream [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) submodule.

## Setup

Tested on WSL2 Ubuntu 22.04 with Python 3.10 and PyTorch 2.9.1+cu128.
Run from the repository root in an isolated Python environment.

~~~bash
git submodule update --init
python -m pip install -r requirements.txt
python -m unittest tests.test_reach -v
~~~

For the optional obstacle scene, copy configs/scene_obstacle.xml into
assets/SO-ARM100/Simulation/SO101/ before running python -m envs.scene_demo.

## Train and compare

Weights, logs and generated figures stay local. Use new output directories on repeat runs.

~~~bash
python -m training.train runs/strict42 --mm 3 --seed 42
python -m deployment.export runs/strict42
python -m experiments.evaluate runs/test_ik --mm 3 --start 410000
python -m experiments.evaluate runs/test_strict42 runs/strict42/actor.npz --mm 3 --start 410000
python -m experiments.audit runs/test_ik runs/test_strict42
~~~

The comparison uses 100 paired targets and requires 25 consecutive samples
within 3 mm at 50 Hz. Episodes time out after 5 seconds of simulation.

## Visualization

The interactive demo requires both trained policies, WSLg, Tk and the Windows
font at /mnt/c/Windows/Fonts/msyh.ttc. It does not connect to hardware.

~~~bash
python -m training.train runs/pilot01 --mm 10 --seed 42
python -m deployment.export runs/pilot01
python -m visualization.demo
~~~

The optional experiments.report module expects the complete local experiment
suite, including training seeds 43 and 44 and the original and corrected policy runs.
