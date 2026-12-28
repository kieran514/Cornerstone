#!/usr/bin/env bash
# Download and prepare MGL scenes: MAPILLARY_TOKEN=... ./prepare_mgl.sh toulouse [more scenes]
set -euo pipefail
cd "$(dirname "$0")"
: "${MAPILLARY_TOKEN:?Set MAPILLARY_TOKEN (https://www.mapillary.com/dashboard/developers)}"
[ $# -gt 0 ] || { echo "Usage: $0 scene [scene ...]" >&2; exit 1; }
# the C++ runtime of this environment is newer than the one of the system
export LD_LIBRARY_PATH="$PWD/.conda-prep/lib" PYTHONNOUSERSITE=1
exec .conda-prep/bin/python -m maploc.data.mapillary.prepare --token "$MAPILLARY_TOKEN" --locations "$@"
