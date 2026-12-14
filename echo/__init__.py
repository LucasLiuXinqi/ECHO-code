"""ECHO gripper library.

Everything the gripper needs to run, with no transport layer attached: the
servo protocol, the encoder protocol, the joint-angle controller, and the
config and path handling they share. A ROS 2 node, a teleop script, and a test
all drive the same objects.

    from echo import HandController

    with HandController.from_config() as hand:
        hand.arm()
        hand.set_joint_targets({"index_main": 0.4})
        hand.update()

The calibration scripts in `calibration/` were consolidated from a research
codebase in which each script carried its own copy of the AS5600 protocol
constants, the wrap-around angle math, and the terminal rendering helpers.
Those live here once instead.
"""

from echo.config import (
    CALIBRATION_DIR,
    OUTPUT_DIR,
    REPO_ROOT,
    default_encoder_endpoints_path,
    load_yaml,
    write_yaml,
)
from echo.controller import (
    ControllerError,
    FourBarLinkage,
    HandController,
    MotorConfig,
    MotorState,
)
from echo.encoder_stream import (
    EncoderSample,
    EncoderStream,
    FrameDecoder,
    FrameError,
)
from echo.motorbus import HLSBus, MotorBusError, PositionLimit
from echo.motorconfig import MotorConfigError

__all__ = [
    "CALIBRATION_DIR",
    "OUTPUT_DIR",
    "REPO_ROOT",
    "ControllerError",
    "EncoderSample",
    "EncoderStream",
    "FourBarLinkage",
    "FrameDecoder",
    "FrameError",
    "HLSBus",
    "HandController",
    "MotorBusError",
    "MotorConfig",
    "MotorConfigError",
    "MotorState",
    "PositionLimit",
    "default_encoder_endpoints_path",
    "load_yaml",
    "write_yaml",
]
