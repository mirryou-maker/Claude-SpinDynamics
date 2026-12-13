#!/bin/bash
# Runs all cases of README.md. MX3 = mumax3 3.11 executable; PY = python.
cd "$(dirname "$0")"; mkdir -p out
for dt in 1e-13 2.5e-14; do
  for b in windows-msvc-cuda windows-msvc-cuda-f32; do
    "$PY" ringdown_csd.py ../../build/$b/python out/csd_${b##*-}_$dt.npz $dt
  done
  sed "s/SOLVER/SetSolver(4)\nFixDt = $dt/" ringdown.mx3 > out/mx3_rk4_$dt.mx3
  "$MX3" -http "" -f out/mx3_rk4_$dt.mx3 > /dev/null
done
sed "s/SOLVER/SetSolver(5)/" ringdown.mx3 > out/mx3_rk45_default.mx3
"$MX3" -http "" -f out/mx3_rk45_default.mx3 > /dev/null
echo RUN_ALL_DONE
