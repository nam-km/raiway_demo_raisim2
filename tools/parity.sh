#!/usr/bin/env bash
# Replays every exported expert's training rollout through the demo's controller (tools/parity_dump.py, build/raiway_parity).
# usage: [TASKS="jumpup gap"] tools/parity.sh <training repo> <data dir holding the runs> [env cfg for runs without git_info.txt] [python]
set -euo pipefail
cd "$(dirname "$0")/.."
train="$(realpath "$1")" data="$(realpath "$2")" env_cfg="${3:-}" py="${4:-python3}"
[ -x build/raiway_parity ] || { echo "build first: cmake -S . -B build && cmake --build build -j8"; exit 1; }
# raisim_env.sh reads unset variables
set +u
source "${RAISIM2LIB_DIR:-../raisim2Lib}/raisim_env.sh" >/dev/null
set -u
out="$(mktemp -d)"
status=0
for task in ${TASKS:-jumpup gap jumpdown crawl}; do
  checkpoint="$data/$(awk '$1 == "checkpoint" {print $2}' rsc/raiway/experts/$task/policy.txt)"
  args=(--train "$train" -w "$checkpoint" -o "$out/$task.txt")
  # a crawl needs the time to drive along its slab
  [ "$task" = crawl ] && args+=(--seconds 7)
  if [ ! -f "$(dirname "$checkpoint")/git_info.txt" ]; then
    [ -n "$env_cfg" ] || { echo "$checkpoint has no git_info.txt: name the env cfg"; exit 1; }
    args+=(--env_cfg "$env_cfg")
  fi
  OMP_NUM_THREADS=1 "$py" tools/parity_dump.py "${args[@]}"
  ./build/raiway_parity "$out/$task.txt" | grep -v '^\[' || status=1
done
exit $status
