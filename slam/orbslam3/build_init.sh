#!/usr/bin/env bash
# Build the stereo-inertial initialisation patch test tree in its own
# workspace root, leaving the pinned tree untouched. Usage: build_init.sh /absolute/workspace
# Produces <workspace>/orb_init/build/adapter/echo_orb_runner with its own build_info.json.
set -euo pipefail
WORKSPACE="${1:?usage: build_init.sh /absolute/workspace}"
ADAPTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INIT="$WORKSPACE/orb_init"
ORB_REVISION=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
PANGOLIN_REVISION=aff6883c83f3fd7e8268a9715e84266c42e2efe3
mkdir -p "$INIT/src"
# Fresh clones at the pinned revisions: the pinned tree's working copy is never reused.
if [[ ! -d "$INIT/src/ORB_SLAM3/.git" ]]; then
  git clone --quiet https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$INIT/src/ORB_SLAM3"
  git -C "$INIT/src/ORB_SLAM3" checkout --quiet --detach "$ORB_REVISION"
fi
if [[ ! -d "$INIT/src/Pangolin/.git" ]]; then
  git clone --quiet https://github.com/stevenlovegrove/Pangolin.git "$INIT/src/Pangolin"
  git -C "$INIT/src/Pangolin" checkout --quiet --detach "$PANGOLIN_REVISION"
fi
# Both patch scripts start from upstream text: restore it so a changed patch rebuilds cleanly.
git -C "$INIT/src/ORB_SLAM3" checkout --quiet -- .
python3 "$ADAPTER_DIR/patch_init.py" "$INIT/src/ORB_SLAM3"
# The pinned build steps (patch_upstream.py, Pangolin, DBoW2, g2o, ORB, adapter, vocabulary).
bash "$ADAPTER_DIR/build.sh" "$INIT"
# Re-record provenance with the init patch named explicitly (its diff is in `patches` anyway).
python3 "$ADAPTER_DIR/build_info.py" "$INIT" "$ADAPTER_DIR" "$ADAPTER_DIR/patch_init.py"
python3 - "$INIT/build/adapter/build_info.json" <<'EOF'
import json, sys
info = json.load(open(sys.argv[1]))
assert "ECHO-INIT" in info["patches"], "init patch not present in the built tree"
print("orb_init runner:", info["artifact_hashes"]["build/adapter/echo_orb_runner"][:16], "init patch", info["init_patch_script_sha256"][:16])
EOF
