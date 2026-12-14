# Models of the hand

`echo_hand.urdf` and `echo_hand.xml` (MuJoCo) are generated from the CAD. Both use `meshes/`.

- Six links and five joints: `thumb`, `index_main`, `index_tip`, `ring_main`, `ring_tip` (the wide finger). Zero is the
  open pose and positive closes. Ranges: thumb 42°, proximal joints 78°, distal joints 105°.
- The linkages and gears are not modelled as joints: a finger link turns about its own joint axis.
- Only the pads' rubber layer collides: three pads on the thumb, one on each fingertip, and one band across each
  finger's middle link. Other parts pass through objects.
- Masses add up to 700 g, the two wrist cameras included. Inertias assume uniform density in each part.
- The frames `pad_*` sit on the printed pad faces, z pointing outward (`pad_index_mid` and `pad_ring_mid` on the middle
  links).

## Wrist cameras

The two wrist cameras are fixed links, `wrist_cam_up` and `wrist_cam_low`, drawn with their holders. Each has a child
frame at the lens, `wrist_cam_up_optical` and `wrist_cam_low_optical`: z along the view, x to the image's right, y down.
The lens frames are taken from the camera's CAD body, not measured on a real camera.

Both cameras use the same fisheye module type; each module has its own calibration, in the ROS camera_info format
(OpenCV's fisheye model, equidistant with four coefficients): `cameras/wrist_fisheye_640x400.yaml` for the up camera
and `cameras/wrist_fisheye_low_640x400.yaml` for the low one (each also at 1280 x 800). The orientation of the up
camera's image about its lens axis was checked against real camera frames.

MuJoCo renders pinhole cameras only. `fisheye.py` builds the real fisheye image from six 90° pinhole cameras at each
lens (`wrist_cam_up_cube0` to `_cube5`), reading each pixel along its ray through the calibrated lens. The output has the
recordings' size, 640 x 400, with the real lens's image circle: 77° from the axis, about 154° across. Beyond about
65° from the axis the lens model is extrapolated. The plain pinhole cameras
`wrist_cam_up` and `wrist_cam_low` (120°) are kept for quick use.

```python
import sys; sys.path.insert(0, "hardware/urdf")
import fisheye
mujoco.mj_forward(m, d)
image = fisheye.Fisheye(m, "wrist_cam_up").render(d)   # 400 x 640 x 3, the calibrated fisheye
```

## Driving it in MuJoCo

`echo_hand.xml` has one position actuator per joint, named like the joint. The control is the joint target in radians,
limited to the joint's range.

| | Thumb, proximal joints | Distal joints |
| --- | --- | --- |
| Force limit | 3.43 N m (HLS3930M stall torque) | 2.78 N m (HLS3915M through the 2:1 gears) |
| Gain kp | 5 N m/rad | 5 N m/rad |
| Armature, damping | 0.005 kg m², 0.3 N m s/rad | the same |

The gain, armature and damping are nominal values for a geared servo, not measured on the real hand. With them a joint
reaches 90 % of its range in about 0.25 s. The URDF has no actuators.

```bash
python -m mujoco.viewer --mjcf=hardware/urdf/echo_hand.xml
```

```python
import mujoco
m = mujoco.MjModel.from_xml_path("hardware/urdf/echo_hand.xml")
d = mujoco.MjData(m)
d.ctrl[m.actuator("index_main").id] = 1.0      # rad
for _ in range(500):
    mujoco.mj_step(m, d)
print(d.joint("index_main").qpos)              # close to 1.0
