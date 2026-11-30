#!/usr/bin/env bash
# Idle-host throughput campaign for review items M4, M5, M11 (2026-11-28).
# Run ONLY while holding the bench_guard lock (acquired by the caller):
#   python D:/dev-cache/scripts/bench_guard.py acquire --host local ...
# Results go to a separate store so the 2026-07 idle campaign stays intact.
set -u
cd "$(dirname "$0")/../.."
PYG=D:/anaconda3/python.exe
LOG=benchmarks/results/rerun_20261128.log
export CSD_RESULTS_STORE="$(pwd)/benchmarks/results/all_solvers_20261128.json"
SCEN="S2 S1 X1 X2 X3 X4 S3 S5"

idle() {  # record idle state before/after each block (M11)
  echo "=== idle $1 $(date -Iseconds)" >> "$LOG"
  $PYG D:/dev-cache/scripts/bench_guard.py check --host local >> "$LOG" 2>&1
  nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm --format=csv,noheader >> "$LOG"
}

: > "$LOG"
idle start
echo "=== Claude-SD (4 builds)" >> "$LOG"
py -3.13 -u benchmarks/run_throughput_cs.py $SCEN >> "$LOG" 2>&1
idle after-cs
echo "=== mumax3 + MuMax-CO" >> "$LOG"
py -3.13 -u benchmarks/run_throughput_mumax.py $SCEN >> "$LOG" 2>&1
idle after-mumax
echo "=== mumax+" >> "$LOG"
py -3.13 -u benchmarks/run_throughput_mumaxplus.py $SCEN >> "$LOG" 2>&1
idle after-mumaxplus
echo "=== batching (M4)" >> "$LOG"
BENCH_NO_LOCK=1 $PYG -u benchmarks/batching/bench_batching.py benchmarks/batching/batching_20261128.json >> "$LOG" 2>&1
idle end
echo "=== DONE $(date -Iseconds)" >> "$LOG"
