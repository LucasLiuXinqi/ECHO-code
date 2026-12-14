# CAD

| Folder | Parts |
| --- | --- |
| `hand/step`, `hand/stl` | 29 parts of the robot hand |
| `glove/step`, `glove/stl` | 27 parts of the glove |

Use the STEP files to change a part and the STL files to print it. STL units are millimetres. Each part sits in its own
CAD frame, so turn it as you need for printing. [`parts.csv`](parts.csv) lists how many of each part to make, its size and
its volume. `hand_kinematics.json` has the joint axes and limits.

Pairs to know:

- Print **two** of `Index_mount`, `Distal_Pin` and `Main_Joint_Cap` for the hand.
- `Adapter_Xarm_FWD` and `Adapter` are two versions of the plate between the hand and an xArm7 flange. `Adapter_Xarm_FWD`
  points the hand forward along the flange axis.
- The wrist-camera parts are `Cam` (two per device), `UpCam_*` for the up camera and `LowCam_*` for the low one; the
  glove adds `Cam_Frame`.

Servos, bearings, screws and encoder boards are bought parts and are not redistributed here: see [`../bom`](../bom).
