#!/usr/bin/env bash
# Timed production runs (loops x2 repetitions, FMR x1) for L, C, F under the bench_guard lock.
# usage: bash benchmarks/layered_stack_example/run_bench.sh   (from the repo root, Git Bash)
set -u
cd "$(dirname "$0")/../.."
BG="${BENCH_GUARD:-python bench_guard.py}"   # idle check + benchmark lock helper (site-specific)
O=benchmarks/layered_stack_example/results/bench
mkdir -p "$O"
export OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
DM=${DM:-1e-8}   # BB stop criterion (default 1e-6 is not converged on F, see README)
PURPOSE="layered stack example (Claude-SD layered-z vs uniform grids, CPU)"

$BG check --host local --seconds 30 > "$O/idle_before.txt" 2>&1
# wait for idle up to 10 min (local PC is never idle: campus security software), then --force.
# --force still refuses when another project's lock is active.
if $BG acquire --host local --purpose "$PURPOSE" --hours 3 --max-wait-hours 0.17 > "$O/lock.txt" 2>&1; then
  echo "lock: acquired after idle wait" >> "$O/lock.txt"
else
  echo "lock: not idle within 10 min -> --force (load recorded in idle_before/after)" >> "$O/lock.txt"
  $BG acquire --host local --purpose "$PURPOSE" --hours 3 --force >> "$O/lock.txt" 2>&1 || { echo "acquire failed"; cat "$O/lock.txt"; exit 1; }
fi
$BG status >> "$O/lock.txt" 2>&1
date -Iseconds > "$O/start.txt"

for rep in 1 2; do
  for k in L C F; do
    py -3.13 benchmarks/layered_stack_example/run_loop.py $k "$O" --dm $DM --tag "_rep$rep" > "$O/loop_${k}_rep$rep.log" 2>&1
  done
done
for k in L C F; do
  py -3.13 benchmarks/layered_stack_example/run_fmr.py $k "$O" > "$O/fmr_$k.log" 2>&1
done

date -Iseconds > "$O/end.txt"
$BG check --host local --seconds 30 > "$O/idle_after.txt" 2>&1
$BG release --host local
$BG status >> "$O/lock.txt" 2>&1
echo done
