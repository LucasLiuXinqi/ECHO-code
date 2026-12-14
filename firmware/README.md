# Firmware

Two small programs for the glove's sensor board, an ARM computer running Linux:

- `encoder_daemon`: reads up to five AS5600 encoders at a fixed rate and serves them over TCP, with board timestamps.
- `imu_daemon`: reads every sample of the LSM6DSV IMU and serves them over TCP.

Both need `arm-linux-gnueabihf-gcc` and `adb`.

```bash
firmware/encoder_daemon/build.sh && firmware/imu_daemon/build.sh
firmware/board_daemons.sh install            # once: start script and settings on the board
firmware/encoder_daemon/start_enc_daemon.sh
firmware/imu_daemon/start_imu_daemon.sh
firmware/board_daemons.sh status
```

Which daemon starts at boot, its port and its arguments are in `board/echo_daemons.conf`. The start script assumes the
board of our build: its own camera program keeps running, and stopping that program takes the board off USB.
