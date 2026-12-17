#!/bin/bash
# Attach to the next whole target of an infer.py job with stdout redirected.
set -eu
pid=$1
log=$2
mkdir -p perf
wait_for_target() {
    local lines
    lines=$(wc -l < "$log")
    while [ "$(wc -l < "$log")" -eq "$lines" ]; do
        kill -0 "$pid"
        sleep 0.5
    done
}
wait_for_target
sleep 5h &
sentinel=$!
trap 'kill "$sentinel" 2>/dev/null || true' EXIT
sudo -n perf stat -x, -o perf/100000.stat -e cycles:u,instructions:u,cache-misses:u \
    -p "$pid" -- tail --pid="$sentinel" -f /dev/null &
stat=$!
sudo -n perf record -F 199 -e cycles:u -o perf/100000.data \
    -p "$pid" -- tail --pid="$sentinel" -f /dev/null &
record=$!
wait_for_target
kill "$sentinel"
wait "$stat"
wait "$record"
tail -1 "$log"
cat perf/100000.stat
