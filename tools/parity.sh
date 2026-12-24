#!/usr/bin/env bash
# Runs an episode of the exported policy in the training env (tools/parity_dump.py) and again in the demo (build/raiway_parity).
# usage: tools/parity.sh <training repo> <data dir holding the run> [python] --track STAIRS --level 12 [--random --seed 7] [--float64]
set -euo pipefail
cd "$(dirname "$0")/.."
train="$(realpath "$1")" data="$(realpath "$2")"
shift 2
py=python3
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then py="$1"; shift; fi
[ -x build/raiway_parity ] || { echo "build first: cmake -S . -B build && cmake --build build -j8"; exit 1; }
# raisim_env.sh reads unset variables
set +u
source "${RAISIM2LIB_DIR:-../raisim2Lib}/raisim_env.sh" >/dev/null
set -u
out="$(mktemp -d)"
checkpoint="$data/$(awk '$1 == "checkpoint" {print $2}' rsc/raiway/policy/policy.txt)"
OMP_NUM_THREADS=1 "$py" tools/parity_dump.py --train "$train" -w "$checkpoint" -o "$out/dump.txt" "$@"
./build/raiway_parity "$out/dump.txt"
