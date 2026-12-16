#!/usr/bin/env bash
# Convergence / noise-floor runs (untimed) -> results/noise. Production settings: dm 1e-8, step 10 mT.
# usage: bash benchmarks/layered_stack_example/run_noise.sh   (from the repo root, Git Bash)
set -u
cd "$(dirname "$0")/../.."
O=benchmarks/layered_stack_example/results/noise
mkdir -p "$O"
export OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
R=benchmarks/layered_stack_example
for k in L C F; do
  for dm in 1e-6 1e-7 1e-8; do
    [ -f "$O/result_${k}_dm$dm.json" ] || py -3.13 $R/run_loop.py $k "$O" --dm $dm --tag _dm$dm > "$O/${k}_dm$dm.log" 2>&1
  done
  [ -f "$O/result_${k}_step5.json" ] || py -3.13 $R/run_loop.py $k "$O" --dm 1e-8 --step 5 --tag _step5 > "$O/${k}_step5.log" 2>&1
done
for k in L C; do
  py -3.13 $R/run_fmr.py $k "$O" --rtol 1e-5 --atol 1e-7 --tag _tight > "$O/fmr_${k}_tight.log" 2>&1
done
echo noise done
