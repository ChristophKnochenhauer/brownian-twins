#!/usr/bin/env bash
# Run the experiments of a plan file on one or several GPUs.
#
# Usage: scripts/run_plan.sh PLAN [GPU ...]
#
# Every line of the plan holds the arguments of one call of twins-generate. The lines are
# distributed over the GPUs in turn, and every GPU works through its lines one after the other in
# a background process which survives the end of the SSH session. The output goes to
# logs/<plan>_gpu<N>.log. Finished batches are kept, so running the same command again continues
# an interrupted plan. Stop the processes with scripts/stop.sh.
set -euo pipefail
self=$(readlink -f "$0")
root=$(dirname "$(dirname "$self")")

if [ "${1:-}" = "--worker" ]; then
    # Internal mode: run_plan.sh --worker PLAN INDEX COUNT GPU PIDFILE
    plan=$2 index=$3 count=$4 gpu=$5 pidfile=$6
    cd "$root"
    echo $$ >"$pidfile"
    trap 'rm -f "$pidfile"' EXIT
    mapfile -t jobs < <(grep -vE '^[[:space:]]*(#|$)' "$plan")
    for j in "${!jobs[@]}"; do
        if ((j % count == index)); then
            echo "=== $(date '+%F %T') GPU $gpu, job $((j + 1))/${#jobs[@]}: ${jobs[$j]}"
            # shellcheck disable=SC2086
            CUDA_VISIBLE_DEVICES=$gpu .venv/bin/twins-generate ${jobs[$j]} \
                --fid legacy_tensorflow clean ||
                echo "!!! $(date '+%F %T') job failed: ${jobs[$j]}"
        fi
    done
    echo "=== $(date '+%F %T') GPU $gpu: all jobs done"
    exit 0
fi

plan=${1:?usage: scripts/run_plan.sh PLAN [GPU ...]}
shift
gpus=("$@")
[ ${#gpus[@]} -gt 0 ] || gpus=(0)
[ -f "$plan" ] || { echo "Plan $plan not found."; exit 1; }
plan=$(readlink -f "$plan")
cd "$root"
[ -x .venv/bin/twins-generate ] || { echo "Run scripts/setup.sh first."; exit 1; }

mkdir -p logs
name=$(basename "$plan" .txt)
for gpu in "${gpus[@]}"; do
    pidfile="logs/${name}_gpu${gpu}.pid"
    if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "Plan $name is already running on GPU $gpu (process $(cat "$pidfile"))."
        exit 1
    fi
done

# Download the Inception network and the reference statistics before the workers need them.
.venv/bin/twins-fid --prepare

for i in "${!gpus[@]}"; do
    gpu=${gpus[$i]}
    log="logs/${name}_gpu${gpu}.log"
    pidfile="logs/${name}_gpu${gpu}.pid"
    setsid nohup "$self" --worker "$plan" "$i" "${#gpus[@]}" "$gpu" "$pidfile" \
        >>"$log" 2>&1 </dev/null &
    echo "GPU $gpu: started, output in $log"
done
echo "Follow the progress with: tail -f logs/${name}_gpu*.log"
