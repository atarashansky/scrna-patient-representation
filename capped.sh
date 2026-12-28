#!/usr/bin/env bash
# ./capped.sh <command...>   Runs one heavy job at a time (lock), on the efficiency cores, with a hard memory limit so that a
# runaway job is stopped alone instead of exhausting the machine. MEM (default 14G) and CORES (default 20-27) can be overridden.
exec flock runs/.heavy.lock systemd-run --user --scope -q -p MemoryMax=${MEM:-14G} -p MemorySwapMax=0 taskset -c ${CORES:-20-27} "$@"
