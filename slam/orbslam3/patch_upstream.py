#!/usr/bin/env python3
"""Apply small, recorded integration changes to the pinned external ORB tree."""
import argparse
from pathlib import Path
import subprocess

REVISION = "4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"


def replace_once(path, old, new):
    """Apply one source fix; a no-op when already applied, an error if upstream text changed."""
    text = path.read_text()
    if new in text: return
    if text.count(old) != 1: raise ValueError(f"unexpected upstream text in {path}")
    path.write_text(text.replace(old, new))


def patch(root):
    root = Path(root)
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise ValueError(f"expected ORB revision {REVISION}, got {actual}")
    cmake = root / "CMakeLists.txt"
    text = cmake.read_text()
    # Pangolin v0.8's sigslot headers require C++14. Keep upstream's feature macro.
    cmake.write_text(text.replace("-std=c++11", "-std=c++14"))
    # GCC 11 defaults to C++17. g2o's Eigen aligned new/delete macros then differ
    # from ORB's C++14 call sites, causing optimizer double frees at runtime.
    for dependency in ("g2o", "DBoW2"):
        path = root / "Thirdparty" / dependency / "CMakeLists.txt"
        text = path.read_text()
        if "set(CMAKE_CXX_STANDARD 14)" not in text:
            path.write_text("set(CMAKE_CXX_STANDARD 14)\n" + text)
    # Upstream bug: KannalaBrandt8 stereo reads camera 2's distortion from the Camera1 keys.
    settings = root / "src/Settings.cc"
    text = settings.read_text()
    anchor = 'float cy = readParameter<float>(fSettings,"Camera2.cy",found);'
    if text.count(anchor) != 2: raise ValueError("unexpected upstream text in Settings.cc")
    start = text.rindex(anchor)  # the second Camera2.cy read is the KannalaBrandt8 branch
    block = text[start:start + 600]
    keys = [f'readParameter<float>(fSettings,"Camera{c}.k{i}",found);' for c in (1, 2) for i in range(1, 5)]
    if not all(k in block for k in keys[4:]):
        if not all(block.count(k) == 1 for k in keys[:4]): raise ValueError("unexpected KannalaBrandt8 camera 2 block")
        for old, new in zip(keys[:4], keys[4:]): block = block.replace(old, new)
        settings.write_text(text[:start] + block + text[start + 600:])
    # Upstream bug: for fisheye stereo a keyframe's map-point indices span left and right
    # keypoints, but mvKeysUn holds only the left ones; relocalization read past its end.
    # Use the same left/right selection as the other SearchByProjection overloads.
    replace_once(root / "src/ORBmatcher.cc",
                 "float rot = pKF->mvKeysUn[i].angle-CurrentFrame.mvKeysUn[bestIdx2].angle;",
                 "float rot = ((pKF->NLeft == -1) ? pKF->mvKeysUn[i] : (i < (size_t)pKF->NLeft) ? pKF->mvKeys[i]"
                 " : pKF->mvKeysRight[i - pKF->NLeft]).angle-CurrentFrame.mvKeysUn[bestIdx2].angle;")
    header = root / "include/System.h"
    text = header.read_text()
    if "friend class EchoObserver;" not in text:
        if text.count("private:") != 1:
            raise ValueError("unexpected System.h layout")
        header.write_text(text.replace("private:", "private:\n    friend class EchoObserver;", 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    patch(parser.parse_args().source)
