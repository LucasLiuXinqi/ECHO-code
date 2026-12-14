<h1 align="center">ECHO</h1>

<p align="center"><b>Wear its hand. Teach the robot.</b></p>

<p align="center">
  <a href="https://lucasliuxinqi.github.io/ECHO-website/">Project page</a> ·
  <a href="https://lucasliuxinqi.github.io/ECHO-website/#film">Film</a> ·
  <a href="https://lucasliuxinqi.github.io/ECHO-website/specs.html">Specs</a> ·
  <a href="hardware/cad">CAD</a> ·
  <a href="hardware/bom">BOM (draft)</a> ·
  <a href="https://lucasliuxinqi.github.io/ECHO-website/assembly.html">Assembly (coming soon)</a>
</p>

<p align="center">
  <img src="docs/media/teleop.gif" width="640" alt="A person wearing the glove picks up a bottle; the robot hand on an xArm7 copies the motion in real time">
</p>

<p align="center"><i>The glove drives an xArm7 and the ECHO hand in real time (1× speed).</i></p>

**ECHO: Embodiment-Aligned Hardware for Accessible Dexterous Skill Acquisition**<br>
[Xinqi (Lucas) Liu](https://lucasliuxinqi.github.io/), [Shenji Wan](https://openreview.net/profile?id=~Shenji_Wan1) · New York University

ECHO is a three-finger robot hand and a wearable glove built as twins. They have the same five joints, the same fingertip
shapes and the same two wrist cameras, so the glove and the robot get matched camera views. Because the joints match,
the glove's joint angles are the hand's servo targets: the hand needs no retargeting.

## What one glove does

- **Teleoperate.** Wear the glove and drive a robot arm and the hand in real time. Your wrist steers the arm; your
  fingers drive the hand.
- **Demonstrate without a robot.** Record a task with no robot in the room. The glove tracks its own wrist with a stereo
  pair and an IMU, so the robot can replay the recording. On replay, the hand's finger joints follow the glove's
  recording with a median error of **0.3 %** of joint travel (four finger joints; the thumb, on a temporary stand-in
  servo, is not included).
- **Train policies.** Glove recordings become training episodes: wrist poses, joint targets and both camera views. A
  diffusion policy trained only on glove data grasps and lifts a ball on the robot.

With no cameras in the room, the glove's tracked wrist path differed from a robot arm's path by **1.3 mm** (median) over 19
test paths, after aligning the two paths in position, rotation and scale. This measures how well the two paths agree, not
absolute accuracy.

## The pair

<p align="center"><img src="docs/media/pair.jpg" width="760" alt="Exploded views of the glove and the robot hand, part by part"></p>

| | Hand | Glove |
| --- | --- | --- |
| Fingers | thumb, index, one wide finger | the same |
| Joints | 5, driven by Feetech serial-bus servos (3× HLS3930M, 2× HLS3915M) | 5, read by AS5600 magnetic encoders at 100 Hz |
| Joint travel | thumb 42°, proximal 78°, distal 105° | the same joints |
| Size, mass | 182 × 119 × 112 mm, 700 g | |
| Largest opening | 112 mm thumb to index, 116 mm thumb to wide finger | |
| Wrist cameras | two synchronised 180° fisheyes, 24 fps | the same model, the same places |
| Wrist pose | from the arm | stereo cameras and an IMU on the glove (SLAM) |
| Parts | about US$350 | about US$80, without the SLAM module |

### In simulation

<p align="center"><img src="docs/media/sim_hand.jpg" width="760" alt="The URDF hand model in MuJoCo in three poses (open, pinch, wrap): one colour per link, joint axes, camera view directions and the pads' collision layers marked"></p>

The same CAD gives a URDF and a MuJoCo model of the hand, with one position actuator per joint limited to the servos'
torques. Above, each link has its own colour; black rods are the joint axes, magenta arrows the wrist cameras' view
directions, and orange the pads' collision layers. The poses above (open, pinch, wrap) are reached by driving those actuators. The model also has both wrist
cameras with their calibrated fisheye lens (`hardware/urdf/fisheye.py` renders the fisheye image in MuJoCo). See [`hardware/urdf`](hardware/urdf).

```python
import mujoco
m = mujoco.MjModel.from_xml_path("hardware/urdf/echo_hand.xml")
d = mujoco.MjData(m)
d.ctrl[m.actuator("index_main").id] = 1.0   # radians
for _ in range(500): mujoco.mj_step(m, d)
```

## Get started

You need Linux, Python 3.10 or newer, and `adb` for the glove's sensor board. The tests need no hardware:

```bash
git clone https://github.com/LucasLiuXinqi/ECHO-code.git && cd ECHO-code
pip install -e ".[test]" && python -m pytest -q
cp scripts/site.example.sh scripts/site.sh      # then fill in your arm, board, cameras and folders
```

Then, one step at a time:

| Step | Command | Details |
| --- | --- | --- |
| 1. Build both devices | print the parts, order the [draft BOM](hardware/bom) | [`hardware`](hardware) |
| 2. Calibrate | encoders, servo end points, cameras | [`calibration`](calibration) |
| 3. Drive the hand with the glove | `scripts/teleop_hand.sh`, then `scripts/teleop_hand.sh --arm` | [`teleoperation`](teleoperation) |
| 4. Drive the arm as well | `scripts/track_live.sh NAME` and `scripts/teleop_arm.sh` | [`slam`](slam) |
| 5. Record without a robot | `scripts/record_demo.sh --task pick_ball` | [`data_collection`](data_collection) |
| 6. Build episodes and replay | `scripts/process_demo.sh NAME`, then `scripts/replay.sh EPISODE` | [`learning`](learning) |

> [!IMPORTANT]
> Every script that can move hardware only reads and logs until you add `--arm` (and `--hand` for replay).

## Repository

| Folder | Contents |
| --- | --- |
| [`hardware/cad`](hardware/cad) | every printed part of both devices, as STEP and STL |
| [`hardware/bom`](hardware/bom) | bill of materials, **draft**: servos, bearings, screws, encoders, cameras |
| [`hardware/urdf`](hardware/urdf) | the hand as URDF and MuJoCo models, with actuators and the wrist cameras |
| [`firmware`](firmware) | encoder and IMU daemons for the glove's sensor board |
| [`calibration`](calibration) | glove encoders, servo end points, lookup tables, fisheye cameras |
| [`teleoperation`](teleoperation) | the glove drives the hand and an xArm7; replay of a recording |
| [`data_collection`](data_collection) | recorder for the glove |
| [`slam`](slam) | wrist tracking with ORB-SLAM3, live and offline |
| [`learning`](learning) | turns a recording into episodes: wrist poses, joint targets, camera views |
| [`scripts`](scripts) | one command per step |
| [`echo`](echo) | drivers and the hand controller |

## Status

This is an early release. Still to come:

- Step-by-step assembly instructions and print settings.
- The final BOM: prices, suppliers and the hand's screws.
- The wrist-camera model and the sensor board's supplier.
- Policy training code.

Questions, bug reports and photos of your builds are welcome in [Issues](https://github.com/LucasLiuXinqi/ECHO-code/issues).

## Safety

> [!WARNING]
> The arm and the hand can injure people and break things. Keep the emergency stop in reach, start slowly, and check the
> limits in `teleoperation/xarm_slam_teleop.py` for your own setup first: they were chosen for one xArm7 on one table.

## Licence

Code is under [MIT](LICENSE), hardware (`hardware/`) under [CERN-OHL-P v2](LICENSE-hardware), and `slam/orbslam3/` under
[GPL-3.0](slam/orbslam3/LICENSE), because it builds on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3).

## Acknowledgements

We thank Professor Lerrel Pinto and the GRAIL lab at NYU for the use of their lab equipment.

## Citation

```bibtex
@misc{echo2026,
  title  = {{ECHO}: Embodiment-Aligned Hardware for Accessible Dexterous Skill Acquisition},
  author = {Liu, Xinqi and Wan, Shenji},
  year   = {2026},
  url    = {https://lucasliuxinqi.github.io/ECHO-website/}
}
```
