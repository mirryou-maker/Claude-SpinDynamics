#!/usr/bin/env bash
# Local session (RTX 5060 Ti). Takes and releases the bench_guard lock itself.
cd "$(dirname "$0")/../../.."; D=benchmarks/results/heun_matched; G="py -3.13 D:/dev-cache/scripts/bench_guard.py"
export PY_CSD=D:/anaconda3/python.exe PY_MXP="py|-3.13"
$G acquire --host local --force --purpose "Claude-SD matched-Heun supplement" --hours 4 > $D/lock.txt 2>&1
for m in graph therm tile dyn; do py -3.13 -u $D/run_heun_matched.py $m $D/$m.json > $D/$m.log 2>&1; done
$G release --host local >> $D/lock.txt 2>&1
echo ALL_DONE >> $D/dyn.log
