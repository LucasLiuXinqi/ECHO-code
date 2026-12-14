#!/usr/bin/env python3
"""Stereo-inertial initialisation patch for a SEPARATE ORB-SLAM3 tree.

Never applied to the pinned tree. Three changes, stereo-inertial only, each announced on
stdout with an ECHO-INIT prefix so a run's backend.log proves which rules were in force:

1. LocalMapping: a keyframe pair under 2 cm before VIBA 2 no longer resets the map; it
   only stops accumulating "moving time" (upstream's own dist > 0.05 rule).
2. Tracking: a lost frame after the IMU is initialised and before VIBA 2 goes to
   RECENTLY_LOST and recovers like after VIBA 2, instead of resetting the active map.
   A loss before the IMU is initialised still resets (v1 of this patch did not, and
   keyframes inserted while lost without an IMU prediction corrupted the map).
3. LocalMapping: the IMU is not initialised until the keyframes span 10 cm of travel
   (v2 forced fast init and let the IMU initialise on a map built while the rig was
   still; gravity and accelerometer bias are then inseparable and the run diverged).
   Upstream's acceleration check on the visual initialisation is kept.

The rules protect monocular scale; with a known stereo baseline the scale is observable.
"""
import argparse
from pathlib import Path
import subprocess

REVISION = "4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"


def replace_once(path, old, new):
    text = path.read_text()
    if new in text: return
    if text.count(old) != 1: raise ValueError(f"unexpected upstream text in {path}")
    path.write_text(text.replace(old, new))


def patch(root):
    root = Path(root)
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION: raise ValueError(f"expected ORB revision {REVISION}, got {actual}")

    # 1. Keep the map through a < 2 cm keyframe pair (stereo only).
    replace_once(root / "src/LocalMapping.cc",
        "                            if((mTinit<10.f) && (dist<0.02))\n"
        "                            {\n"
        "                                cout << \"Not enough motion for initializing. Reseting...\" << endl;\n",
        "                            if((mTinit<10.f) && (dist<0.02) && !mbMonocular)\n"
        "                            {\n"
        "                                static unsigned long echoInitKept = 0;\n"
        "                                if((echoInitKept++ % 50) == 0)\n"
        "                                    cout << \"ECHO-INIT: stereo, keeping the map through a <2 cm keyframe pair (upstream resets); count \" << echoInitKept << endl;\n"
        "                            }\n"
        "                            else if((mTinit<10.f) && (dist<0.02))\n"
        "                            {\n"
        "                                cout << \"Not enough motion for initializing. Reseting...\" << endl;\n")

    # 2. Lost before VIBA 2: recover instead of resetting (stereo only).
    replace_once(root / "src/Tracking.cc",
        "                if(!pCurrentMap->isImuInitialized() || !pCurrentMap->GetIniertialBA2())\n"
        "                {\n"
        "                    cout << \"IMU is not or recently initialized. Reseting active map...\" << endl;\n"
        "                    mpSystem->ResetActiveMap();\n"
        "                }\n",
        "                if(pCurrentMap->isImuInitialized() && !pCurrentMap->GetIniertialBA2() && mSensor == System::IMU_STEREO)\n"
        "                {\n"
        "                    cout << \"ECHO-INIT: stereo, lost after IMU init and before VIBA 2: RECENTLY_LOST instead of a map reset\" << endl;\n"
        "                }\n"
        "                else if(!pCurrentMap->isImuInitialized() || !pCurrentMap->GetIniertialBA2())\n"
        "                {\n"
        "                    cout << \"IMU is not or recently initialized. Reseting active map...\" << endl;\n"
        "                    mpSystem->ResetActiveMap();\n"
        "                }\n")

    # 3. Stereo: do not initialise the IMU on a map built while the rig was still (gravity
    #    direction and accelerometer bias are not separable without motion). Wait for 10 cm of
    #    keyframe travel instead; upstream reached the same effect with its resets.
    replace_once(root / "src/LocalMapping.cc",
        "    mFirstTs=vpKF.front()->mTimeStamp;\n"
        "    if(mpCurrentKeyFrame->mTimeStamp-mFirstTs<minTime)\n"
        "        return;\n",
        "    mFirstTs=vpKF.front()->mTimeStamp;\n"
        "    if(mpCurrentKeyFrame->mTimeStamp-mFirstTs<minTime)\n"
        "        return;\n"
        "    if(!mbMonocular && !mpCurrentKeyFrame->GetMap()->isImuInitialized())\n"
        "    {\n"
        "        float echoPath = 0.f;\n"
        "        for(size_t i = 1; i < vpKF.size(); i++) echoPath += (vpKF[i]->GetCameraCenter() - vpKF[i-1]->GetCameraCenter()).norm();\n"
        "        if(echoPath < 0.10f)\n"
        "        {\n"
        "            static unsigned long echoWaits = 0;\n"
        "            if((echoWaits++ % 50) == 0) cout << \"ECHO-INIT: stereo, waiting for 10 cm of keyframe motion before IMU init (\" << echoPath << \" m)\" << endl;\n"
        "            return;\n"
        "        }\n"
        "    }\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    patch(parser.parse_args().source)
