# Wrist tracking

The glove's stereo cameras and IMU give its wrist pose through [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), with two
changes to how it starts:

- `orbslam3/patch_init.py` relaxes the start of stereo-inertial tracking, so slow hand motion does not reset the map.
- `orbslam3/warm_start.patch` starts from a known IMU bias while the glove is at rest. Live tracking uses it.

```bash
slam/orbslam3/build_init.sh /absolute/workspace        # offline tracking; clones ORB-SLAM3 and Pangolin
```

For live tracking, commit the second patch to a clone of ORB-SLAM3 and build that:

```bash
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git /tmp/orb && cd /tmp/orb
git checkout -b echo 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
git apply /path/to/ECHO/slam/orbslam3/warm_start.patch && git commit -am "ECHO warm start"
/path/to/ECHO/slam/orbslam3/build_warm.sh /absolute/workspace /tmp/orb "$(git rev-parse HEAD)"
```

`live/live_slam.py` reads the sensor board and sends poses over UDP to the arm program. Both need a camera and IMU
calibration of your own glove.

Accuracy, checked against a robot arm over 19 programmed runs: 1.3 mm median position error (3.1 mm at the 95th percentile),
comparing the shape of the two paths.
