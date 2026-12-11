#!/usr/bin/env bash
# Replays a training rollout of the default policy through the demo's controller (tools/parity_dump.py, build/raiway_parity).
# usage: tools/parity.sh <training repo> <data dir holding the runs> [python] [parity_dump.py options, e.g. --terrain HOLES --level 0.2]
set -euo pipefail
cd "$(dirname "$0")/.."
train="$(realpath "$1")" data="$(realpath "$2")" py="${3:-python3}"
shift $(( $# < 3 ? $# : 3 ))
[ -x build/raiway_parity ] || { echo "build first: cmake -S . -B build && cmake --build build -j8"; exit 1; }
# raisim_env.sh reads unset variables
set +u
source "${RAISIM2LIB_DIR:-../raisim2Lib}/raisim_env.sh" >/dev/null
set -u
out="$(mktemp -d)"
name="$(awk -F'\t' '$1 == "default" {print $2}' rsc/raiway/policies.txt)"
checkpoint="$data/$(awk '$1 == "checkpoint" {print $2}' "rsc/raiway/policies/$name/policy.txt")"
OMP_NUM_THREADS=1 "$py" tools/parity_dump.py --train "$train" -w "$checkpoint" -o "$out/dump.txt" "$@"
./build/raiway_parity "$out/dump.txt"
