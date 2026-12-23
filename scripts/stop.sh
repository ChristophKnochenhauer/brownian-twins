#!/usr/bin/env bash
# Stop all background processes started by scripts/run_plan.sh.
#
# Usage: scripts/stop.sh
# Finished batches are kept, so the plans can be continued later with scripts/run_plan.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

shopt -s nullglob
for pidfile in logs/*.pid; do
    pid=$(cat "$pidfile")
    if kill -0 "$pid" 2>/dev/null; then
        # The worker is the leader of its own process group, which includes the running job.
        kill -TERM -- "-$pid" && echo "stopped $(basename "$pidfile" .pid) (process group $pid)"
    fi
    rm -f "$pidfile"
done
