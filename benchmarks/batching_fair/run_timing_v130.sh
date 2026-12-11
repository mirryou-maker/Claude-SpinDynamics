#!/bin/bash
# v1.3.0 re-time (2026-12-09): same steps as run_timing.sh in ~/work/bfair130; f32 MPS K list
# extended to 1,2,4,8,16,32 (union with results_f32/scripts/run_timing_f32.sh) and the n=1 tiling added.
# Timed part of the fair batching benchmark.  Run ONLY while the bench_guard
# lock for this host is held (acquired from the Windows side:
#   python D:/dev-cache/scripts/bench_guard.py acquire --host ubuntu98 ...).
# MPS: user-level daemon with a private pipe directory (no root needed; only
# clients that set CUDA_MPS_PIPE_DIRECTORY use it).  Always stopped at exit.
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$BENCH_HOST" = "ubuntu98" ]; then conda activate csdb; else conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH; fi
cd ~/work/bfair130
export MX3_TMP=$HOME/work/bfair130/mx3tmp; rm -rf "$MX3_TMP"; mkdir -p "$MX3_TMP" results
D64=$HOME/work/bfair130/csd/build/linux-gcc-cuda/python
F32=$HOME/work/bfair130/csd/build/linux-gcc-cuda-f32/python
MPSD=$HOME/work/bfair130/mps
mps_on()  { mkdir -p $MPSD/pipe $MPSD/log; export CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe CUDA_MPS_LOG_DIRECTORY=$MPSD/log; nvidia-cuda-mps-control -d; }
mps_off() { echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe nvidia-cuda-mps-control 2>/dev/null; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; sleep 2; }
trap mps_off EXIT

{
  date; hostname; uname -r; nvidia-smi; nvidia-smi -q -d CLOCK,PERFORMANCE,POWER
  ~/go/bin/mumax3 -v 2>&1 | head -4; nvcc --version | tail -2; cat csd/GIT_HEAD
  free -m; uptime
} > results/env_timing.txt 2>&1

set -x
CSD_PY=$D64 python bench_csd.py batched results/csd_batched_f64.json
CSD_PY=$F32 python bench_csd.py batched results/csd_batched_f32.json
python bench_mx3.py single results/mx3_single.json
BENCH_REPEATS=3 CSD_PY=$D64 python bench_csd.py concurrent results/csd_conc_f64_nomps.json nomps
BENCH_REPEATS=3 NS=8,16,64 python bench_mx3.py concurrent results/mx3_conc_nomps.json nomps
mps_on
BENCH_REPEATS=3 K_LIST=1,2,4,8,16,32 CSD_PY=$D64 python bench_csd.py concurrent results/csd_conc_f64_mps.json mps
BENCH_REPEATS=3 K_LIST=1,2,4,8,16,32 CSD_PY=$F32 python bench_csd.py concurrent results/csd_conc_f32_mps.json mps
BENCH_REPEATS=3 NS=8,16,64 K_LIST=1,2,4,8,16,32 python bench_mx3.py concurrent results/mx3_conc_mps.json mps
mps_off
BENCH_REPEATS=3 K_LIST=1,4,16 CSD_PY=$F32 python bench_csd.py concurrent results/csd_conc_f32_nomps.json nomps
python bench_mx3.py tiled results/mx3_tiled.json
NS=1 python bench_mx3.py tiled results/mx3_tiled_n1.json
{ date; nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv; uptime; } > results/env_timing_end.txt 2>&1
echo TIMING_DONE
