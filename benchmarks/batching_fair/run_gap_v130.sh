#!/bin/bash
# v1.3.0 supplement to run_timing_v130.sh (2026-12-11): narrower tiling gaps and more
# replicas per launch (both codes).  Run only under the bench_guard lock of this host.
#   BENCH_HOST=ubuntu94|ubuntu98 bash run_gap_v130.sh > gap.log 2>&1
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$BENCH_HOST" = "ubuntu98" ]; then conda activate csdb; else conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH; fi
cd ~/work/bfair130
export MX3_TMP=$HOME/work/bfair130/mx3tmp_gap; rm -rf "$MX3_TMP"; mkdir -p "$MX3_TMP" results_gap
F32=$HOME/work/bfair130/csd/build/linux-gcc-cuda-f32/python
export TILE_GEOM=repeat
{ date; uname -r; nvidia-smi; cat csd/GIT_HEAD; uptime; } > results_gap/env_gap.txt 2>&1
set -x
CASES=macro R_LIST=256,1024,4096,16384,65536 CSD_PY=$F32 python bench_csd.py batched results_gap/csd_batched_f32_macro.json
CASES=8,16,32 R_LIST=256,1024,4096 CSD_PY=$F32 python bench_csd.py batched results_gap/csd_batched_f32_grid.json
NS=8,16 GAPS=0.25,0.5,1 TILE_R=256,1024,4096 python bench_mx3.py tiled results_gap/mx3_tiled_gap.json
NS=32 GAPS=0.25,0.5,1 TILE_R=64,256,1024 python bench_mx3.py tiled results_gap/mx3_tiled_gap32.json
NS=1 GAPS=1 TILE_R=256,1024,4096,16384,65536 python bench_mx3.py tiled results_gap/mx3_tiled_n1.json
{ date; nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv; uptime; } > results_gap/env_gap_end.txt 2>&1
echo GAP_DONE
