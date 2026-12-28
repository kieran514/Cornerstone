#!/usr/bin/env bash
# Download only the validation images of 11 other MGL cities, into datasets/MGL_val.
# Usage: MAPILLARY_TOKEN=... ./prepare_val_cities.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${MAPILLARY_TOKEN:?Set MAPILLARY_TOKEN (https://www.mapillary.com/dashboard/developers)}"
export LD_LIBRARY_PATH="$PWD/.conda-prep/lib" PYTHONNOUSERSITE=1
failed=()
for city in sanfrancisco_hayes montrouge avignon berlin lemans nantes vilnius helsinki milan sanfrancisco_soma paris; do
  [ -f "datasets/MGL_val/$city/tiles.pkl" ] && continue
  .conda-prep/bin/python -m maploc.data.mapillary.prepare --token "$MAPILLARY_TOKEN" \
    --data_dir datasets/MGL_val --split_filename "$PWD/tools/splits_val_only.json" --locations "$city" || failed+=("$city")
done
[ ${#failed[@]} -eq 0 ] && echo "All cities ready." || { echo "Failed: ${failed[*]}"; exit 1; }
