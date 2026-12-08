#!/usr/bin/env bash
# Minimizer benchmark on a Linux GPU host (phase D). Run AFTER the host is idle
# and inside a bench lock taken from the Windows side, e.g.
#   python D:/dev-cache/scripts/bench_guard.py acquire --host ubuntu98 --purpose "CSD minimizer bench" --hours 4
#   ssh ubuntu98 'bash ~/repos/csd_v130/benchmarks/minimizer_bench/run_host.sh'
#   python D:/dev-cache/scripts/bench_guard.py release --host ubuntu98
# Env: CSD (repo), MUMAX3 (exe), OUT (output dir).
set -euo pipefail
[ -f "$HOME/activate_sci.sh" ] && . "$HOME/activate_sci.sh"
CSD=${CSD:-$HOME/repos/csd_v130}
MUMAX3=${MUMAX3:-$HOME/mumax3/mumax3.11.1_linux_cuda12.9/mumax3}
OUT=${OUT:-$HOME/work/minimizer_bench/$(date +%Y%m%d_%H%M)}
B=$CSD/benchmarks/minimizer_bench
mkdir -p "$OUT"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
{
  echo "host $(hostname)  $(date -Is)"
  echo "csd $(git -C "$CSD" rev-parse --short HEAD)  dirty=$(git -C "$CSD" status --porcelain -- src include python | wc -l)"
  nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader
  uptime
  ps -eo pcpu,comm --sort=-pcpu | head -6
} > "$OUT/env_start.txt"
python3 "$B/run_bench.py" csd "$CSD/build/linux-gcc-cuda/python"     "$OUT" | tee "$OUT/csd_f64.log"
python3 "$B/run_bench.py" csd "$CSD/build/linux-gcc-cuda-f32/python" "$OUT" | tee "$OUT/csd_f32.log"
python3 "$B/run_bench.py" mx3 "$MUMAX3"                              "$OUT" | tee "$OUT/mx3.log"
python3 "$B/run_bench.py" eval "$CSD/build/linux-gcc-cuda/python"    "$OUT" | tee "$OUT/eval.log"
{ date -Is; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime; } > "$OUT/env_end.txt"
echo "done: $OUT"
