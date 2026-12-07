#!/bin/bash
# Timed re-benchmark after the f32 BatchedDemagGPU fix (2026-12-01).
# Same scripts/configuration as ../../run_timing_key.sh (bench_csd.py,
# bench_mx3.py, fair_common.py unchanged; bench_mx3_gaps.py = bench_mx3.py with
# a TILE_GAPS env so that only the gap = 1x tiling is re-run).
# Run ONLY while the bench_guard lock for this host is held.
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$(hostname)" = "ubuntu-CYY98" ]; then conda activate csdb; else conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH; fi
cd ~/work/bfair32
export MX3_TMP=$HOME/work/bfair32/mx3tmp; rm -rf "$MX3_TMP"; mkdir -p "$MX3_TMP" results
D64=$HOME/work/bfair32/csd/build/linux-gcc-cuda/python
F32=$HOME/work/bfair32/csd/build/linux-gcc-cuda-f32/python
MPSD=$HOME/work/bfair32/mps
mps_on()  { mkdir -p $MPSD/pipe $MPSD/log; export CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe CUDA_MPS_LOG_DIRECTORY=$MPSD/log; nvidia-cuda-mps-control -d; }
mps_off() { echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe nvidia-cuda-mps-control 2>/dev/null; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; sleep 2; }
trap mps_off EXIT
{ date; hostname; nvidia-smi; nvidia-smi -q -d CLOCK,PERFORMANCE; ~/go/bin/mumax3 -v 2>&1 | head -4; nvcc --version | tail -2; cat csd/GIT_HEAD; free -m; uptime; } > results/env_timing.txt 2>&1
set -x
export CASES=macro,8,16,32,64
CSD_PY=$F32 R_LIST=1,64,256,1024 python bench_csd.py batched results/csd_batched_f32.json
CSD_PY=$D64 R_LIST=1,64,256,1024 python bench_csd.py batched results/csd_batched_f64.json
mps_on
BENCH_REPEATS=3 K_LIST=1,2,4,8,16 CSD_PY=$F32 python bench_csd.py concurrent results/csd_conc_f32_mps.json mps
BENCH_REPEATS=3 K_LIST=1,2,4,8,16 CSD_PY=$D64 python bench_csd.py concurrent results/csd_conc_f64_mps.json mps
mps_off
TILE_GAPS=1 NS=8,16,32,64 python bench_mx3_gaps.py tiled results/mx3_tiled_g1.json
TILE_GAPS=1 NS=1 python bench_mx3_gaps.py tiled results/mx3_tiled_g1_n1.json
{ date; nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv; uptime; } > results/env_timing_end.txt 2>&1
echo TIMING_DONE
