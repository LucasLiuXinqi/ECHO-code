# Sourced by every script here.
set -euo pipefail
ECHO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export ECHO
SITE="${ECHO_SITE:-$ECHO/scripts/site.sh}"
[ -f "$SITE" ] || { echo "copy scripts/site.example.sh to scripts/site.sh and fill it in" >&2; exit 2; }
# shellcheck disable=SC1090
. "$SITE"
PY="${ECHO_PYTHON:-python3}"
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "set $v in $SITE" >&2; exit 2; }; done; }
