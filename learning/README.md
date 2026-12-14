# Episodes

`build_episode.py` turns a recorded session and its tracked wrist path into one episode per demonstration. An episode folder
has `steps.npz` (times, five joint values, wrist poses, a valid flag per step), the chosen camera views and `meta.json` with
the checks that were made. `scripts/process_demo.sh` runs it.

Joint values go from 0 (open) to 1 (closed). Frames and cropping are in `calibration/config/hand_frames.yaml`: measure that
file again for your own build. Policy training code is not part of this release.
