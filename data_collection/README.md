# Recording

`scripts/record_demo.sh` records one session with the glove. No robot is needed. A session holds the stereo cameras, the
IMU, both wrist fisheyes and the five joint encoders.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r data_collection/requirements-recording.txt
gcc -O2 -o data_collection/build/umi_capture data_collection/umi_capture.c      # fisheye capture helper
scripts/record_demo.sh --task pick_ball
```

1. The program checks the sensors and saves a preview of both fisheyes. Look at it, then press Enter.
2. Hold still, then move the glove as the prompt says. This starts the wrist tracking.
3. Press Enter to start a demonstration and Enter to end it. Then Enter keeps it, `f` marks it failed and `d` discards it.
4. `q` ends the session.

The recorder needs the sensor board's message definitions (`visio-schema`), which come from the board's supplier.
`scripts/process_demo.sh` turns the session into episodes.
