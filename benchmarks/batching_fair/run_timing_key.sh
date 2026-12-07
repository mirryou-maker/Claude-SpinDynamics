#!/bin/bash
# Reduced repeat of run_timing.sh on the key grid sizes (used on ubuntu98,
# the RTX 3070 Ti host of the manuscript's 30-74x numbers).  Run only while
# the bench_guard lock for this host is held.
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$(hostname)" = "ubuntu-CYY98" ]; then conda activate csdb; else conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH; fi
cd ~/work/bfair
export MX3_TMP=$HOME/work/bfair/mx3tmp; rm -rf "$MX3_TMP"; mkdir -p "$MX3_TMP" results_key
D64=$HOME/work/bfair/csd/build/linux-gcc-cuda/python
MPSD=$HOME/work/bfair/mps
mps_on()  { mkdir -p $MPSD/pipe $MPSD/log; export CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe CUDA_MPS_LOG_DIRECTORY=$MPSD/log; nvidia-cuda-mps-control -d; }
mps_off() { echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPSD/pipe nvidia-cuda-mps-control 2>/dev/null; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; sleep 2; }
trap mps_off EXIT
{ date; hostname; nvidia-smi; nvidia-smi -q -d CLOCK,PERFORMANCE; ~/go/bin/mumax3 -v 2>&1 | head -4; nvcc --version | tail -2; cat csd/GIT_HEAD; free -m; uptime; } > results_key/env_timing.txt 2>&1
set -x
export CASES=macro,8,16,32,64
CSD_PY=$D64 R_LIST=1,64,256,1024 python bench_csd.py batched results_key/csd_batched_f64.json
BENCH_REPEATS=3 K_LIST=1,4 CSD_PY=$D64 python bench_csd.py concurrent results_key/csd_conc_f64_nomps.json nomps
NS=8,16,32,64 python bench_mx3.py single results_key/mx3_single.json
mps_on
BENCH_REPEATS=3 K_LIST=1,2,4,8,16 CSD_PY=$D64 python bench_csd.py concurrent results_key/csd_conc_f64_mps.json mps
BENCH_REPEATS=3 NS=16,64 K_LIST=1,2,4,8 python bench_mx3.py concurrent results_key/mx3_conc_mps.json mps
mps_off
NS=8,16,32 python bench_mx3.py tiled results_key/mx3_tiled.json
NS=1 python bench_mx3.py tiled results_key/mx3_tiled_n1.json
{ date; nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv; uptime; } > results_key/env_timing_end.txt 2>&1
echo TIMING_DONE
