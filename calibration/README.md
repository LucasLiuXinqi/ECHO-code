# Calibration

Every build differs: printing, servo horns, magnets and linkages all vary. Calibration gives each joint its true open and
closed positions. Repeat it for a joint whenever you replace its servo, horn or magnet.

## The three stages

Run them in order. Stage 3 reads the endpoints stage 2 produced.

| Stage | What it does | Tool |
| --- | --- | --- |
| 1 | Glove encoder endpoints — raw open/closed counts per joint | [`calibrate_glove.py`](calibrate_glove.py) |
| 2 | Robot motor endpoints — jog each servo to its limits | [`calibrate_motors.py`](calibrate_motors.py) |
| 3 | Motor→encoder lookup tables — sweep each motor, record the encoder | [`calibrate_lookup.py`](calibrate_lookup.py) |

## Requirements

```bash
pip install -r requirements.txt
```

- Python 3.10+
- `adb`, with the sensor board attached — the AS5600 encoders are read over
  I2C from the board, not from the host (stages 1 and 3)
- A serial connection to the motor bus (stages 2 and 3)
- A terminal. The capture tools are interactive and render a live readout.

Copy the motor config template and set your serial port:

```bash
cp config/motors.example.yaml config/motors.yaml
```

Check both halves are reachable before starting:

```bash
adb devices                              # expect one device listed
./diagnostics/scan_encoders.sh --scan-only
./diagnostics/diag_motors.py             # pings every servo, torque off
```

## Stage 1 — glove encoder endpoints

```bash
./calibrate_glove.py                                # all five joints
./calibrate_glove.py --joints index_tip --buses 7   # recalibrate just one
./calibrate_glove.py --mapping thumb:5,index_tip:6  # skip auto-detection
```

By default the tool first checks sensor-board mux buses 5–12 for connected
encoders. It then asks you to move only the named joint for four seconds to
identify its bus, including the final remaining encoder. Insufficient motion
or coupled movement can be retried without restarting. Fix any magnet-health
warning before mapping. No previous joint-to-bus mapping is assumed.

For each joint you are prompted to move the glove to OPEN, then CLOSED. The
script averages a burst of samples at each pose and records magnet diagnostics
alongside the value.

**Bus assignment.** The AS5600's I2C address is fixed at `0x36` and has no
address-select pins, so two encoders can never share a bus — a bus number
identifies a joint. By default the script finds the mapping by asking you to
waggle one joint at a time and watching which encoder moves. Pass `--mapping` to
skip that if you already know the wiring.

**Recalibrating a subset is safe.** Calibrating one joint merges into the
existing file and leaves the other four untouched; the previous file is backed
up next to itself first.

Results are written to `output/glove_encoder_endpoints.yaml` (gitignored —
these values describe *your* build and are meaningless on anyone else's). Set
`ECHO_CALIBRATION_OUTPUT` to write them elsewhere.

### Checking the result

```bash
./diagnostics/read_joints.sh
```

Prints all five joints normalized to 0.0 (open) → 1.0 (closed) at ~10 Hz. Every
joint should sweep the full range smoothly and reach both ends. A joint that
tops out at 0.8, or jumps discontinuously, means a bad capture or a marginal
magnet — recalibrate that joint.

### What good looks like

| Field | Healthy | Bad |
| --- | --- | --- |
| `jitter_counts` | single digits | tens — joint still moving, or marginal airgap |
| `status` | `0x20` (MD set) | `0x00` no magnet, `0x30` too far, `0x28` too close |
| `delta_counts_shortest` | several hundred | near zero — the joint barely moved between poses |

`delta_counts_shortest` uses the shorter way around the circle, so joints whose
travel crosses the encoder's zero point measure correctly rather than reading as
almost a full revolution backwards.

## Stage 2 — robot motor endpoints

Jog each servo by hand to its two mechanical limits and capture the position at
each. This bounds every later motion: stage 3 sweeps between these, and the
driver refuses to command outside them.

```bash
./calibrate_motors.py                    # every joint, in order
./calibrate_motors.py --joints thumb     # one joint
./calibrate_motors.py --dry-run          # try the interface, no serial port
```

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| ←/→ | jog | ↑/↓ | step size |
| `[` `]` | speed | `a` `z` | acceleration |
| `o` | capture OPEN | `c` | capture CLOSED |
| `s` | sync target to present | `e` | toggle enabled |
| `w` | write to config | `q` | next joint |

The selected finger motor moves **only** when you press ←/→. Before each index
or ring joint, the tool displays a thumb-clearance prompt. After you check the
mechanism and press **Enter**, it positions the thumb using its saved endpoints:

- **Index joints:** thumb **CLOSED**.
- **Ring joints:** thumb **OPEN**.

The thumb is held under torque while you jog that finger, then released when
the joint finishes or the tool exits. For **index_tip**, `index_main` is also
positioned and held **OPEN**; for **ring_tip**, `ring_main` is held **OPEN**.
Calibrate and save each main joint before its tip. Missing prerequisite endpoints
prevent all clearance motion.

Clearance positioning commands the measured endpoint using servo speed and
acceleration limits, then checks readback within **12 counts**. It does not wait
at tiny intermediate targets, which can provide insufficient position error to
overcome friction. If the pose is not reached within the timeout, calibration
does not start. All clearance motors are released afterward, including on failure.
Calibrate and save both thumb endpoints first. Press `q` at the clearance prompt
to stop before motion.

Use `--thumb-current-limit N` to override only the thumb's clearance current cap;
the default comes from `thumb.current_limit` in the motor config. The regular
`--current-limit` applies to the selected finger motor. These are servo units,
not milliamps. The same thumb-only override is available for lookup sweeps.

**Leave 20–30 counts of margin inside the hard stops.** A joint resting even
slightly outside its recorded range blocks the controller from starting.

Endpoints are written into `config/motors.yaml`, with a dated copy in
`output/motor_endpoints.yaml`. `open > closed` is normal for joints whose servo
counts down as they close.

If a run stops after saving a joint, resume with `--joints` listing only the
remaining joints. Saved endpoints remain in the config. The motor driver consumes
unicast write acknowledgements before the next transaction and skips unrelated
delayed status packets, preventing a previous joint's torque-off reply from being
mistaken for a failed ping of the next joint. Unicast writes require servo status
acknowledgements; failed writes are reported without retransmitting motion commands.

## Stage 3 — motor→encoder lookup tables

Sweeps each motor across its calibrated range while reading the robot-side
encoder, building the mapping teleoperation uses.

```bash
./calibrate_lookup.py --joints index_tip --encoder-bus 10
./calibrate_lookup.py --joints all --encoder-bus 10
```

`--encoder-bus` is required and has no default **on purpose**. There is
typically one robot-side encoder that gets moved between joints, and the glove
encoders occupy their own buses — sweeping against a glove encoder produces a
table that looks plausible and is entirely wrong.

Before any motion, the tool verifies the magnet on that bus is healthy. A sweep
against an encoder with no magnet records noise rather than failing.

**Tables are direction-specific.** The linkages have free play: with the motor
held, the joint can sit anywhere inside a small dead zone, so the motor position
holding a joint at half travel differs depending on whether it arrived closing or
opening. Closing and opening passes are recorded separately. Measured on
2026-10-13 the gap between the two curves is 4 to 7 % of travel on `index_main`
and 1 to 2.5 % on `ring_main`.

**Loaded pass.** A grasped object pushes the finger toward open, so under
contact the joint settles at the open end of the play zone regardless of how the
motor arrived. The `loaded` pass measures that directly:

```bash
# rubber band from fingertip to hand body, pulling the finger open
./calibrate_lookup.py --joints index_main --encoder-bus 8 --passes loaded --current-limit 800
# or push the fingertip open by hand: the tool waits for Enter at each point
./calibrate_lookup.py --joints index_main --encoder-bus 8 --passes loaded --loaded-prompt \
    --current-limit 800 --repeats 2
```

Push lightly: any force above joint friction takes the play up fully, and more
only adds elastic bend. `--passes` selects which of `closing`, `opening`,
`loaded`, `loaded_closed` (finger pushed closed, the other side of the play) run in each repeat. A sweep that includes `loaded` writes to
`output/<joint>_lookup_loaded/` (override with `--output-suffix`) so the no-load
tables teleop reads are kept. The loaded rows print the servo current and the
position error so you can see how hard the load is. `--current-limit` raises the
per-move current cap for the load; the sweep still rejects points at 65 °C.

**Clearance.** When sweeping an index joint, the thumb is positioned and held
CLOSED; for a ring joint, OPEN. The tool prompts for encoder mounting and
mechanical readiness, verifies magnet health, then uses the saved thumb endpoints
to position it before the sweep. The thumb is released afterward, including on
failure. Both thumb endpoints must already be calibrated.
Tip sweeps additionally position and hold their corresponding main joint OPEN,
using that main joint's calibrated endpoints and configured current limit.

Each joint produces `output/<joint>_lookup/`:

| File | Contents |
| --- | --- |
| `<joint>_observations.csv` | Every sample, including rejected ones and why |
| `<joint>_lookup_table.csv` | The reduced table: `direction, q, p_read, p_cmd` |
| `<joint>_metadata.yaml` | Endpoints, sweep settings, quality stats, warnings |

Check `valid_observations` against `total_observations` in the metadata. Common
rejections:

| Reason | Meaning |
| --- | --- |
| `q_out_of_range` | Encoder moved outside the measured span — usually `--settle-s` too short for the tendon to catch up |
| `encoder_no_magnet` | Magnet lost mid-sweep |
| `motor_error>N` | Commanded and actual position diverged — binding, `current_limit` too low, or a loaded pass pushed too hard (raise `--motor-error-tolerance`; `p_read` is what the table records) |
| `temperature>=N` | Servo overheated; let it cool |

A `non-monotonic q` warning means the table is not usable for interpolation at
that point. Re-run that joint.

## Diagnostics

| Tool | Use |
| --- | --- |
| [`diagnostics/scan_encoders.sh`](diagnostics/scan_encoders.sh) | Which buses have encoders, and magnet health. `--scan-only`, `--once`, `--csv`. |
| [`diagnostics/read_joints.sh`](diagnostics/read_joints.sh) | Live normalized 0–1 joint positions. |
| [`diagnostics/diag_motors.py`](diagnostics/diag_motors.py) | Ping reliability per servo, plus whether each rests inside its calibrated range. |

`diag_motors.py` separates the two causes of a servo that stops replying: if it
fails even at rest and unloaded the fault is wiring or power; if it pings
reliably here but drops under load, overload protection is tripping — raise that
joint's `current_limit`, or find what is binding.

`scan_encoders.sh` reports AGC and field magnitude per encoder. AGC near
mid-scale means a good airgap; the flags are `!` no magnet, `w` too weak/far,
`s` too strong/close. Fix magnet health before calibrating — a sweep against an
encoder with no magnet silently produces plausible-looking garbage.

## Tests

The hardware-independent parts — angle math, wrap-around handling, config
merging — are covered by the repository-wide suite in [`tests/`](../tests).
From the repository root:

```bash
python3 -m pytest tests
```

## Layout

```
calibration/
├── calibrate_glove.py     Stage 1
├── calibrate_motors.py    Stage 2
├── calibrate_lookup.py    Stage 3
├── diagnostics/           Hardware checks
├── config/                Example configs with documented units
└── output/                Your results (gitignored)
```

The stage scripts are thin: the hardware protocols and the math live in the
top-level [`echo/`](../echo) package, which teleoperation and the examples
import too.

```
echo/
├── as5600.py    Encoder protocol, angle math, sample reader
├── motorbus.py  Feetech HLS servo driver
├── motorconfig.py  Motor config loading and parameter fallback
├── config.py    Repo-relative paths, YAML helpers
└── tui.py       Live terminal readout and prompts
```

The servo driver in [`echo/motorbus.py`](../echo/motorbus.py) is a clean-room
implementation of the FEETECH serial protocol for the HLS family, so
calibration has no dependency on a vendor sample file.

Every stage script adds the repo root to `sys.path` before importing, so they
run straight from a clone. `pip install -e .` also works and is what the
teleoperation and example code assumes.
