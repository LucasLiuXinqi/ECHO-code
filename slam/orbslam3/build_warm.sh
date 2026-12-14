#!/usr/bin/env bash
# Build the IMU warm-start ORB-SLAM3 (branch echo-imu-warmstart of LucasLiuXinqi/ORB_SLAM3: upstream 4452a3c,
# the ECHO integration fixes, init patch v3 and the warm start, as commits) in its own workspace root, leaving the
# pinned and orb_init trees untouched. Without the warm-start settings keys it behaves like orb_init.
# Usage: build_warm.sh /absolute/workspace GIT_SOURCE COMMIT
#   GIT_SOURCE: a repository that has COMMIT, e.g. a local clone of upstream with warm_start.patch committed
#   or https://github.com/LucasLiuXinqi/ORB_SLAM3.git once the branch is there.
# Produces <workspace>/orb_warm/build/adapter/echo_orb_runner; build_info.json lists the branch commits and the full
# diff to upstream.
set -euo pipefail
WORKSPACE="${1:?usage: build_warm.sh /absolute/workspace GIT_SOURCE COMMIT}"
SOURCE="${2:?usage: build_warm.sh /absolute/workspace GIT_SOURCE COMMIT}"
COMMIT="${3:?usage: build_warm.sh /absolute/workspace GIT_SOURCE COMMIT}"
ADAPTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WARM="$WORKSPACE/orb_warm"
ORB_REVISION=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
PANGOLIN_REVISION=aff6883c83f3fd7e8268a9715e84266c42e2efe3
mkdir -p "$WARM/src"
ORB="$WARM/src/ORB_SLAM3"
[[ -d "$ORB/.git" ]] || git clone --quiet --no-checkout "$SOURCE" "$ORB"
git -C "$ORB" fetch --quiet "$SOURCE" "+refs/heads/*:refs/remotes/source/*"
# A rebuild of a changed commit starts from a clean tree (no build products are tracked in git).
git -C "$ORB" checkout --quiet --force --detach "$COMMIT"
git -C "$ORB" merge-base --is-ancestor "$ORB_REVISION" HEAD || { echo "commit is not on upstream $ORB_REVISION" >&2; exit 1; }
[[ -z "$(git -C "$ORB" status --porcelain --untracked-files=no)" ]] || { echo "tree not clean" >&2; exit 1; }
if [[ ! -d "$WARM/src/Pangolin/.git" ]]; then
  git clone --quiet https://github.com/stevenlovegrove/Pangolin.git "$WARM/src/Pangolin"
  git -C "$WARM/src/Pangolin" checkout --quiet --detach "$PANGOLIN_REVISION"
fi
ORB_PREPATCHED=1 ORB_BASE_REVISION="$ORB_REVISION" bash "$ADAPTER_DIR/build.sh" "$WARM"
python3 - "$WARM/build/adapter/build_info.json" "$COMMIT" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
assert info["orb_revision"].startswith(sys.argv[2]) or info["orb_revision"] == sys.argv[2], "built a different commit"
assert "ECHO-WARM" in info["patches"] and "ECHO-INIT" in info["patches"], "warm-start or init patch missing"
assert info["orb_worktree_clean"], "uncommitted changes in the built tree"
print("orb_warm runner:", info["artifact_hashes"]["build/adapter/echo_orb_runner"][:16], "commit", info["orb_revision"][:12])
PY
