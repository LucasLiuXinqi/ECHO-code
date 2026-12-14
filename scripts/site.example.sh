# Your setup. Copy to scripts/site.sh (ignored by git) and edit.
export ECHO_DATA=$HOME/echo_data                 # recordings and episodes
export ECHO_PYTHON=$ECHO/.venv/bin/python
export ECHO_BOARD_SERIAL=                        # sensor board, from `adb devices`
export ECHO_FISHEYE=/dev/v4l/by-id/CHANGE_ME     # the glove's fisheye pair
export ECHO_ROBOT_FISHEYE=/dev/v4l/by-id/CHANGE_ME
export ECHO_XARM_IP=                             # xArm controller
export ECHO_SLAM=$HOME/echo_slam                 # workspace given to slam/orbslam3/build_*.sh
export ECHO_CALIBRATION=$HOME/echo_slam/calibration    # camera and IMU calibration of your glove
export ECHO_IMU_BIAS=$HOME/echo_slam/imu_bias.json     # from slam/orbslam3/imu_bias.py, for live tracking
