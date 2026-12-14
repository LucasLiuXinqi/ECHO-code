#!/usr/bin/env bash
# Run on the server, after staging this directory. No system package installation.
# ORB_PREPATCHED=1: <workspace>/src/ORB_SLAM3 is a branch checkout that already carries the ECHO changes as commits
# (build_warm.sh); it is neither cloned nor patched here.
set -euo pipefail
WORKSPACE="${1:?usage: build.sh /absolute/workspace}"
ADAPTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORB_REVISION=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
PANGOLIN_REVISION=aff6883c83f3fd7e8268a9715e84266c42e2efe3
mkdir -p "$WORKSPACE"/{src,build,install,logs,datasets,runs}
if [[ ${ORB_PREPATCHED:-0} != 1 && ! -d "$WORKSPACE/src/ORB_SLAM3/.git" ]]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$WORKSPACE/src/ORB_SLAM3"
  git -C "$WORKSPACE/src/ORB_SLAM3" checkout --detach "$ORB_REVISION"
fi
if [[ ! -d "$WORKSPACE/src/Pangolin/.git" ]]; then
  git clone https://github.com/stevenlovegrove/Pangolin.git "$WORKSPACE/src/Pangolin"
  git -C "$WORKSPACE/src/Pangolin" checkout --detach "$PANGOLIN_REVISION"
fi
[[ "$(git -C "$WORKSPACE/src/Pangolin" rev-parse HEAD)" == "$PANGOLIN_REVISION" ]]
[[ ${ORB_PREPATCHED:-0} == 1 ]] || python3 "$ADAPTER_DIR/patch_upstream.py" "$WORKSPACE/src/ORB_SLAM3"
cmake -S "$WORKSPACE/src/Pangolin" -B "$WORKSPACE/build/pangolin" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORKSPACE/install" \
  -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF
cmake --build "$WORKSPACE/build/pangolin" -j8
cmake --install "$WORKSPACE/build/pangolin"
for dependency in DBoW2 g2o; do
  cmake -S "$WORKSPACE/src/ORB_SLAM3/Thirdparty/$dependency" \
    -B "$WORKSPACE/build/$dependency" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$WORKSPACE/build/$dependency" -j8
done
cmake -S "$WORKSPACE/src/ORB_SLAM3" -B "$WORKSPACE/build/orb" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$WORKSPACE/install"
cmake --build "$WORKSPACE/build/orb" --target ORB_SLAM3 stereo_inertial_euroc stereo_euroc -j8
cmake -S "$ADAPTER_DIR" -B "$WORKSPACE/build/adapter" \
  -DORB_SOURCE="$WORKSPACE/src/ORB_SLAM3" -DCMAKE_PREFIX_PATH="$WORKSPACE/install"
cmake --build "$WORKSPACE/build/adapter" -j4
if [[ ! -f "$WORKSPACE/src/ORB_SLAM3/Vocabulary/ORBvoc.txt" ]]; then
  tar -xzf "$WORKSPACE/src/ORB_SLAM3/Vocabulary/ORBvoc.txt.tar.gz" -C "$WORKSPACE/src/ORB_SLAM3/Vocabulary"
fi
python3 "$ADAPTER_DIR/build_info.py" "$WORKSPACE" "$ADAPTER_DIR"
