#!/bin/sh
# Run from the checkout root. Inputs are an incumbent NPY and the retained NPY.
set -eu
if [ "$#" != 3 ]; then
    echo "Usage: $0 incumbent.npy candidate.npy output-directory" >&2
    exit 2
fi
mkdir -p "$3"
trial=$(cd "$3" && pwd)
scripts=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$scripts/../../.." && pwd)
image=openroad/orfs@sha256:28d98a8139c5091ea04ea367f86bf49bc197ec943e0a3c72cc8c7f141e8df9a9
run_openroad() {
    stage=$1
    arm=$2
    docker run --rm --platform linux/amd64 -e ARM="$arm" \
        -v "$repo/external/MacroPlacement:/source:ro" -v "$trial:/work" \
        -v "$scripts:/scripts:ro" "$image" \
        /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad \
        -threads 2 -exit "/scripts/$stage.tcl" > "$trial/$arm-$stage.log" 2>&1
}
uv run --project "$repo" python "$scripts/export_macros.py" "$1" "$trial/incumbent-macros.tsv"
uv run --project "$repo" python "$scripts/export_macros.py" "$2" "$trial/candidate-macros.tsv"
run_openroad prepare common
for arm in incumbent candidate; do
    run_openroad place "$arm"
    run_openroad route "$arm"
done
