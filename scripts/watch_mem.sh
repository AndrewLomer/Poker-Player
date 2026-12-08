#!/usr/bin/env bash
# Run a command and kill it if free memory gets low (WSL has ~16-24 GB and can crash when it runs out).
#   scripts/watch_mem.sh python scripts/train_seq.py ... > logs/x.log 2>&1
# Kills the command's process group when MemAvailable < MIN_GB (default 2), then prints
# "rc=<exit code> min avail <lowest MemAvailable> GB" on stdout.
MIN_GB=${MIN_GB:-2}
setsid "$@" &
pid=$!
min=999999999
while kill -0 "$pid" 2>/dev/null; do
    avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    (( avail < min )) && min=$avail
    if (( avail < MIN_GB * 1024 * 1024 )); then
        echo "watch_mem: MemAvailable $((avail / 1024)) MB < ${MIN_GB} GB, killing $pid" >&2
        kill -TERM -- "-$pid" 2>/dev/null
        sleep 5
        kill -KILL -- "-$pid" 2>/dev/null
        break
    fi
    sleep 1
done
wait "$pid"
rc=$?
echo "rc=$rc min avail $((min / 1024 / 1024)) GB"
exit $rc
