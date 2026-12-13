#!/bin/bash
# Like-for-like macrospin timing.  Run only under the bench_guard lock of this host.
#   BENCH_HOST=ubuntu94|ubuntu98 bash run_macro_like.sh > macro_like.log 2>&1
source ~/miniforge3/etc/profile.d/conda.sh
if [ "$BENCH_HOST" = "ubuntu98" ]; then conda activate csdb; else conda activate femsd; export PATH=/usr/local/cuda/bin:$PATH; fi
cd ~/work/bfair130
export MX3_TMP=$HOME/work/bfair130/mx3tmp_macro; rm -rf "$MX3_TMP"; mkdir -p "$MX3_TMP" results_macro
export CSD_PY=$HOME/work/bfair130/csd/build/linux-gcc-cuda-f32/python
{ date; uname -r; nvidia-smi; cat csd/GIT_HEAD; uptime; "${MUMAX3:-$HOME/go/bin/mumax3}" -v 2>&1 | head -5; } > results_macro/env.txt 2>&1
python bench_macro_like.py results_macro/macro_like.json
{ date; uptime; nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv; } > results_macro/env_end.txt 2>&1
echo MACRO_DONE
